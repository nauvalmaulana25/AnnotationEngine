"""
AnnotationEngine Desktop - Main Window (Simplified Working Version)
"""
import os
import logging
import posixpath
import tempfile
from pathlib import Path
from typing import Optional, List

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QSplitter, QDockWidget, QToolBar,
    QStatusBar, QMenuBar, QMenu, QFileDialog, QMessageBox,
    QVBoxLayout, QHBoxLayout, QLabel, QProgressBar, QDialog, QScrollArea,
    QFrame, QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox,
    QAbstractItemView, QPushButton, QSizePolicy
)
from PySide6.QtCore import (
    Qt, QSettings, QSize, Signal, Slot, QThread, QTimer, QObject, QEvent
)
from PySide6.QtGui import QAction, QIcon, QKeySequence

from annotation_engine.config import (
    APP_NAME, APP_VERSION, PROJECTS_DIR, TOOL_NAMES, SHORTCUTS,
    SUPPORTED_IMAGE_FORMATS, DEFAULT_SETTINGS
)
from annotation_engine.core.database import (
    get_database, create_project, get_project, get_all_projects,
    update_project, delete_project, get_project_images, add_image, get_image,
    update_image, save_annotation, get_annotation, get_setting, set_setting,
    add_recent_project, clean_database,
    get_projects_by_recency,
    get_project_labels, save_project_labels, rename_label_in_project,
    label_in_use, get_project_annotations, get_last_image_id, set_last_image_id,
    get_project_backup,
)
from annotation_engine.core.image_store import (
    is_db_image, purge_cache, resolve_image_path,
)
from annotation_engine.core.backup_sync import apply_backup_mode
from annotation_engine.ui.theme import ThemeManager
from annotation_engine.ui.widgets.image_grid import ImageGridWidget
from annotation_engine.ui.widgets.sidebar import SidebarWidget
from annotation_engine.ui.widgets.toolbar import AnnotationToolbar
from annotation_engine.ui.widgets.status_bar import AnnotationStatusBar
from annotation_engine.ui.widgets.zoom_widget import ZoomWidget
from annotation_engine.ui.widgets.label_list import LabelListWidget
from annotation_engine.ui.dialogs.project_dialog import ProjectDialog
from annotation_engine.ui.dialogs.import_images import ImportImagesDialog
from annotation_engine.ui.dialogs.import_labels import ImportLabelsDialog
from annotation_engine.ui.dialogs.export_dialog import ExportDialog
from annotation_engine.ui.dialogs.settings_dialog import SettingsDialog
from annotation_engine.ui.dialogs.auto_annotate import AutoAnnotateDialog
from annotation_engine.ui.dialogs.progress_dialog import ProgressDialog
from annotation_engine.ui.dialogs.rename_label import RenameLabelDialog
from annotation_engine.ui.dialogs.convert_to_bbox import (
    CONVERT_SCOPE_SHAPES,
    ConvertToBBoxDialog,
)
from annotation_engine.ui.dialogs.ssh_import import SSHImportDialog
from annotation_engine.ui.canvas import AnnotationCanvas
from annotation_engine.ui.welcome_window import WelcomeWindow
from annotation_engine.utils.encryption import EncryptionManager
from annotation_engine.utils.file_ops import build_labelme_payload, write_labelme_json
from annotation_engine.services.job_queue import JobQueue
from annotation_engine.services.mobile_sam import MobileSAMService
from annotation_engine.services.yolo_service import YOLOService
from annotation_engine.services.yoloe_service import YOLOEService, sanitize_prompts
from annotation_engine.services.keypoint_references import (
    build_reference,
    is_object_shape,
    list_reference_candidates,
    materialise_reference,
    next_group_id,
    objects_with_keypoints,
    polygon_centroid,
    shape_bbox,
    shape_polygon,
    visual_prompt_specs,
)
from annotation_engine.services.grounding_dino import (
    GroundingDINOSync,
    LocalGroundingDINOService,
    grounding_dino_mode,
)
from annotation_engine.services.ssh_client import (
    SSHClient,
    decode_secret,
)
from annotation_engine.services.thumbnail_prefetcher import ThumbnailPrefetcher
from annotation_engine.services.export_service import ExportService
from annotation_engine.services.obb_refine import (
    fallback_rectangle_shape,
    oriented_shape,
)
from annotation_engine.services.ssh_sync import sync_project
from annotation_engine.services.model_manager import (
    ModelDownloadError,
    download_mobile_sam,
    download_yolo_model,
    ensure_yoloe_text_encoder,
    mobile_sam_path,
    mobile_sam_status,
)

# Project root for resources
PROJECT_ROOT = Path(__file__).parent.parent.parent

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Main application window."""
    
    # Signals
    projectLoaded = Signal(int)  # project_id
    imageSelected = Signal(int)  # image_id
    toolChanged = Signal(str)    # tool_name
    
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1400, 900)
        
        # State
        self.current_project_id: Optional[int] = None
        self.current_image_id: Optional[int] = None
        self.current_tool: str = "select"
        self.annotations_dirty: bool = False
        self._suspend_label_persistence: bool = False
        self._label_counts: dict = {}
        self._project_images: List[dict] = []
        self._suspend_autosave: bool = False
        self._mobile_sam: Optional[MobileSAMService] = None
        self._mobile_sam_job: Optional[str] = None
        self._yolo_services: dict = {}
        self._yolo_job: Optional[str] = None
        self._yoloe_services: dict = {}
        self._yoloe_job: Optional[str] = None
        self._dinov2_services: dict = {}
        self._keypoint_job: Optional[str] = None
        self._pending_reference_image_id: Optional[int] = None
        self._reference_return_image_id: Optional[int] = None
        self._local_grounding_dino: dict = {}
        self._grounding_dino_job: Optional[str] = None
        self._grounding_dino_mode: Optional[str] = None
        self._prompt_obb_job: Optional[str] = None
        self._ssh_clients: dict = {}
        self._prefetcher: Optional[ThumbnailPrefetcher] = None
        self._prefetch_project_id: Optional[int] = None
        self._auto_annotate_dialog: Optional[AutoAnnotateDialog] = None
        self._export_dialog = None
        self._managed_jobs: dict = {}
        self._sync_job: Optional[str] = None
        self._sync_progress: Optional[ProgressDialog] = None
        self._backup_job: Optional[str] = None
        self._backup_progress: Optional[ProgressDialog] = None
        self._auto_annotate_warmed: bool = False
        self._prewarm_thread: Optional[QThread] = None
        self._prewarm_worker = None
        
        # Autosave: every edit (including undo/redo) persists shortly after it
        # settles. A single-shot timer coalesces bursts, e.g. a delete that
        # rebuilds the label list, into one write.
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(self._autosave_interval_ms())
        self._autosave_timer.timeout.connect(self._flushAutosave)
        
        # Services
        self.encryption = EncryptionManager()
        self.job_queue = JobQueue(self)
        
        # UI Components
        self.canvas: Optional[AnnotationCanvas] = None
        self.image_grid: Optional[ImageGridWidget] = None
        self.sidebar: Optional[SidebarWidget] = None
        self.toolbar: Optional[AnnotationToolbar] = None
        self.status_bar: Optional[AnnotationStatusBar] = None
        self.zoom_widget: Optional[ZoomWidget] = None
        self.label_list: Optional[LabelListWidget] = None
        
        # Progress dialog
        self.progress_dialog: Optional[ProgressDialog] = None
        
        # ThemeManager is the only owner of the application stylesheet.  Apply
        # the stored theme before building any widget so the first paint is
        # already correct, then refresh the hand-painted parts on every change.
        self._theme = ThemeManager.instance().apply(persist=False)
        self._theme_manager = ThemeManager.instance()
        self._theme_manager.themeChanged.connect(self._onThemeChanged)
        
        self.setupUI()
        self.setupConnections()
        self.restoreSettings()
        self.loadRecentProjectsMenu()
        
        # Show welcome dialog first
        self.showWelcomeDialog()
    
    def setupUI(self):
        """Setup the main UI layout."""
        # Central widget with splitter
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Toolbar
        self.toolbar = AnnotationToolbar(self)
        self.toolbar.setObjectName("main_toolbar")
        self.addToolBar(Qt.TopToolBarArea, self.toolbar)

        # Empty-project banner: a non-blocking pointer to Auto Annotate for
        # freshly imported projects. Dismissal is remembered per project.
        self.empty_project_banner = QFrame()
        self.empty_project_banner.setObjectName("empty_project_banner")
        # The banner is a hint, not content: cap it at its size hint so the
        # splitter below it keeps the remaining height.  Without this the
        # layout split the surplus 50/50 and the banner took 391 px of a 781 px
        # window.
        self.empty_project_banner.setSizePolicy(
            QSizePolicy.Preferred, QSizePolicy.Maximum
        )
        banner_layout = QHBoxLayout(self.empty_project_banner)
        banner_layout.setContentsMargins(12, 6, 12, 6)
        self.empty_project_banner_label = QLabel(
            "This project has no annotations yet. Set up a reference for "
            "auto-annotation, or start drawing manually."
        )
        self.empty_project_banner_label.setWordWrap(True)
        banner_layout.addWidget(self.empty_project_banner_label, 1)

        self.empty_project_banner_button = QPushButton("Open Auto Annotate")
        self.empty_project_banner_button.clicked.connect(
            self.showAutoAnnotate
        )
        banner_layout.addWidget(self.empty_project_banner_button)

        self.empty_project_banner_dismiss = QPushButton("×")
        self.empty_project_banner_dismiss.setFlat(True)
        self.empty_project_banner_dismiss.setFixedWidth(28)
        self.empty_project_banner_dismiss.setToolTip("Dismiss for this project")
        self.empty_project_banner_dismiss.clicked.connect(
            self._dismissEmptyProjectBanner
        )
        banner_layout.addWidget(self.empty_project_banner_dismiss)
        self.empty_project_banner.setVisible(False)
        main_layout.addWidget(self.empty_project_banner)

        # Main splitter (sidebar | canvas).  The stretch factor is what keeps
        # the banner at its size hint instead of sharing the surplus with it.
        self.main_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(self.main_splitter, 1)
        
        # Left sidebar
        self.sidebar = SidebarWidget(self)
        sidebar_dock = QDockWidget("Images", self)
        sidebar_dock.setObjectName("images_dock")
        sidebar_dock.setWidget(self.sidebar)
        sidebar_dock.setFeatures(
            QDockWidget.DockWidgetClosable | 
            QDockWidget.DockWidgetMovable |
            QDockWidget.DockWidgetFloatable
        )
        sidebar_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.addDockWidget(Qt.LeftDockWidgetArea, sidebar_dock)
        
        # Right sidebar
        self.label_list = LabelListWidget(self)
        label_dock = QDockWidget("Labels", self)
        label_dock.setObjectName("labels_dock")
        label_dock.setWidget(self.label_list)
        label_dock.setFeatures(
            QDockWidget.DockWidgetClosable | 
            QDockWidget.DockWidgetMovable |
            QDockWidget.DockWidgetFloatable
        )
        label_dock.setAllowedAreas(Qt.RightDockWidgetArea)
        self.addDockWidget(Qt.RightDockWidgetArea, label_dock)
        
        # Canvas area. LabelMe 7.x requires a QScrollArea for panning,
        # scrolling and zooming to work.
        self.canvas = AnnotationCanvas()
        self.canvas_scroll_area = QScrollArea()
        self.canvas_scroll_area.setObjectName("canvas_scroll_area")
        self.canvas_scroll_area.setFrameShape(QFrame.NoFrame)
        self.canvas_scroll_area.setWidgetResizable(True)
        self.canvas_scroll_area.setWidget(self.canvas)
        self.main_splitter.addWidget(self.canvas_scroll_area)
        
        # Zoom controls get their own toolbar so they stay pinned to the right
        # end of the top bar.  A single toolbar would push them into the
        # overflow menu on narrow windows, because QToolBar sheds its trailing
        # items regardless of action priority.
        self.zoom_widget = ZoomWidget(self.canvas)
        self.zoom_toolbar = QToolBar("Zoom", self)
        self.zoom_toolbar.setObjectName("zoom_toolbar")
        self.zoom_toolbar.setMovable(False)
        self.zoom_toolbar.setFloatable(False)
        zoom_holder = QWidget()
        zoom_layout = QHBoxLayout(zoom_holder)
        zoom_layout.setContentsMargins(0, 0, 0, 0)
        zoom_layout.addStretch(1)
        zoom_layout.addWidget(self.zoom_widget)
        self.zoom_toolbar.addWidget(zoom_holder)
        self.addToolBar(Qt.TopToolBarArea, self.zoom_toolbar)
        # Nothing to zoom until a project is open.
        self.zoom_widget.setEnabled(False)
        
        # Status bar
        self.status_bar = AnnotationStatusBar(self)
        self.setStatusBar(self.status_bar)
        
        # Menu bar
        self.setupMenuBar()
        
        # Set window icon
        icon_path = PROJECT_ROOT / "annotation_engine" / "resources" / "icons" / "app.svg"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
    
    def setupConnections(self):
        """Setup signal-slot connections."""
        # Toolbar signals
        self.toolbar.toolChanged.connect(self.setTool)
        self.toolbar.importImagesRequested.connect(self.importImages)
        self.toolbar.importLabelsRequested.connect(self.importLabels)
        self.toolbar.exportRequested.connect(self.exportDataset)
        self.toolbar.syncRequested.connect(self.syncToServer)
        self.toolbar.autoAnnotateRequested.connect(self.showAutoAnnotate)
        self.toolbar.autoSegmentToggled.connect(self.onAutoSegmentToggled)
        self.toolbar.convertToBBoxRequested.connect(self.showConvertToBBox)
        self.toolbar.undoRequested.connect(self.undo)
        self.toolbar.redoRequested.connect(self.redo)
        self.toolbar.deleteRequested.connect(self.deleteSelected)
        self.toolbar.selectImagesToggled.connect(self.setSelectImagesMode)
        self.toolbar.backupToggled.connect(self.onBackupToggled)
        self.toolbar.welcomeRequested.connect(self.returnToWelcome)
        
        # Sidebar signals
        self.sidebar.imageSelected.connect(self.onImageSelected)
        self.sidebar.imageDoubleClicked.connect(self.onImageDoubleClicked)
        self.sidebar.selectionChanged.connect(self.onSelectionChanged)
        # Thumbnails for remote (SSH) projects fetch images on demand.
        self.sidebar.setImageFetcher(self.ensure_local_image)
        self.sidebar.setPrefetchRequest(self._requestThumbnailPrefetch)
        
        # Canvas signals
        self.canvas.shapeCreated.connect(self.onShapeCreated)
        self.canvas.shapeModified.connect(self.onShapeModified)
        self.canvas.shapeDeleted.connect(self.onShapeDeleted)
        self.canvas.selectionChanged.connect(self.onCanvasSelectionChanged)
        self.canvas.zoomChanged.connect(self.onZoomChanged)
        self.canvas.historyChanged.connect(self.toolbar.setUndoRedoEnabled)
        self.canvas.setLabelProvider(lambda: list(self.label_list.labels.keys()))
        self.canvas.shapesChanged.connect(self.onCanvasShapesChanged)
        # Arrow keys switch images unless a widget needs them or the canvas has
        # a selection to nudge. Application level, because Qt only delivers
        # keys to the focused widget and the canvas starts unfocused.
        QApplication.instance().installEventFilter(self)
        if hasattr(self.canvas, "mouse_moved"):
            self.canvas.mouse_moved.connect(self.onCanvasMouseMoved)
        if hasattr(self.canvas, "status_updated"):
            self.canvas.status_updated.connect(
                lambda text: self.status_bar.showMessage(text, 3000)
            )
        
        # Label list signals
        self.label_list.labelSelected.connect(self.onLabelSelected)
        self.label_list.labelVisibilityChanged.connect(self.onLabelVisibilityChanged)
        self.label_list.labelColorChanged.connect(self.onLabelColorChanged)
        self.label_list.selectShapesRequested.connect(self.onLabelSelectShapes)
        self.label_list.obbRotateRequested.connect(self.onLabelRotateObb)
        self.label_list.deleteShapesRequested.connect(self.onLabelDeleteShapes)
        self.label_list.removeLabelRequested.connect(self.onLabelRemove)
        self.label_list.renameLabelRequested.connect(self.onLabelRename)
        self.label_list.labelsChanged.connect(self._saveProjectLabels)
        self.label_list.instanceClicked.connect(self.onInstanceClicked)
        self.label_list.instanceDeleteRequested.connect(self.onInstanceDelete)
        self.label_list.instanceRenameRequested.connect(self.onInstanceRename)
        self.label_list.instanceDuplicateRequested.connect(
            self.onInstanceDuplicate
        )
        self.label_list.instanceCopyRequested.connect(self.onInstanceCopy)
        self.label_list.instanceConvertRequested.connect(
            self.onInstanceConvert
        )
        self.label_list.instanceReorderRequested.connect(
            self.onInstanceReorder
        )
        self.canvas.setLabelColors(self.label_list.getLabelColors())
        
        # Job queue signals
        self.job_queue.jobStarted.connect(self.onJobStarted)
        self.job_queue.jobProgress.connect(self.onJobProgress)
        self.job_queue.jobFinished.connect(self.onJobFinished)
        self.job_queue.jobFailed.connect(self.onJobFailed)
    
    def setupMenuBar(self):
        """Create menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        new_action = QAction("&New Project", self)
        new_action.setShortcut(QKeySequence.New)
        new_action.triggered.connect(self.newProject)
        file_menu.addAction(new_action)
        
        open_action = QAction("&Open Project", self)
        open_action.setShortcut(QKeySequence.Open)
        open_action.triggered.connect(self.openProject)
        file_menu.addAction(open_action)
        
        ssh_action = QAction("Connect via &SSH…", self)
        ssh_action.setStatusTip("Create a project from images on a remote SSH server")
        ssh_action.triggered.connect(self.connectSSH)
        file_menu.addAction(ssh_action)
        
        file_menu.addSeparator()
        
        import_images_action = QAction("Import &Images...", self)
        import_images_action.setShortcut(QKeySequence("Ctrl+I"))
        import_images_action.triggered.connect(self.importImages)
        file_menu.addAction(import_images_action)
        
        import_labels_action = QAction("Import &Labels...", self)
        import_labels_action.triggered.connect(self.importLabels)
        file_menu.addAction(import_labels_action)
        
        file_menu.addSeparator()
        
        export_action = QAction("&Export Dataset...", self)
        export_action.setShortcut(QKeySequence("Ctrl+E"))
        export_action.triggered.connect(self.exportDataset)
        file_menu.addAction(export_action)
        
        sync_action = QAction("&Sync to Server", self)
        sync_action.setStatusTip("Upload annotations and a database snapshot to the SSH server")
        sync_action.triggered.connect(self.syncToServer)
        file_menu.addAction(sync_action)
        
        # Manual save. Edits autosave, so this is a safety net rather than the
        # normal way to persist work.
        save_action = QAction("&Save Annotation", self)
        save_action.setShortcut(QKeySequence.Save)
        save_action.setStatusTip("Save the current annotation now (Ctrl+S)")
        save_action.triggered.connect(lambda: self.saveAnnotation(silent=False))
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        # Recent projects submenu
        self.recent_menu = file_menu.addMenu("Recent Projects")
        
        file_menu.addSeparator()
        
        welcome_action = QAction("&Welcome Screen...", self)
        welcome_action.setShortcut(QKeySequence("Ctrl+Shift+W"))
        welcome_action.setStatusTip("Return to Welcome Screen to switch or create projects")
        welcome_action.triggered.connect(self.returnToWelcome)
        file_menu.addAction(welcome_action)
        
        close_project_action = QAction("&Close Project", self)
        close_project_action.setShortcut(QKeySequence("Ctrl+W"))
        close_project_action.setStatusTip("Close current project and return to Welcome Screen")
        close_project_action.triggered.connect(self.closeProject)
        file_menu.addAction(close_project_action)
        
        file_menu.addSeparator()
        
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)
        
        # Edit menu
        edit_menu = menubar.addMenu("&Edit")
        
        undo_action = QAction("&Undo", self)
        undo_action.setShortcut(QKeySequence.Undo)
        undo_action.triggered.connect(self.undo)
        edit_menu.addAction(undo_action)
        
        redo_action = QAction("&Redo", self)
        redo_action.setShortcuts(
            [QKeySequence.Redo, QKeySequence("Ctrl+Shift+Z")]
        )
        redo_action.triggered.connect(self.redo)
        edit_menu.addAction(redo_action)
        
        edit_menu.addSeparator()
        
        delete_action = QAction("&Delete", self)
        delete_action.setShortcuts(
            [QKeySequence(Qt.Key.Key_Delete), QKeySequence(Qt.Key.Key_Backspace)]
        )
        delete_action.triggered.connect(self.deleteSelected)
        edit_menu.addAction(delete_action)
        
        select_all_action = QAction("Select &All", self)
        select_all_action.setShortcut(QKeySequence.SelectAll)
        select_all_action.triggered.connect(self.selectAll)
        edit_menu.addAction(select_all_action)
        
        # Tools menu
        tools_menu = menubar.addMenu("&Tools")
        
        for tool_name, label, shortcut in [
            ("select", "Select", "V"),
            ("bbox", "Bounding Box", "B"),
            ("polygon", "Polygon", "P"),
            ("keypoint", "Keypoint", "K"),
            ("obb", "Oriented Box", "O"),
        ]:
            action = QAction(label, self)
            action.setShortcut(QKeySequence(shortcut))
            action.setCheckable(True)
            action.setData(tool_name)
            action.triggered.connect(lambda checked, t=tool_name: self.setTool(t))
            tools_menu.addAction(action)
            setattr(self, f"tool_{tool_name}_action", action)
        
        tools_menu.addSeparator()
        
        auto_annotate_action = QAction("&Auto Annotate...", self)
        auto_annotate_action.setShortcut(QKeySequence("Ctrl+Shift+A"))
        auto_annotate_action.triggered.connect(self.showAutoAnnotate)
        tools_menu.addAction(auto_annotate_action)

        tools_menu.addSeparator()

        # The toolbar actions themselves, so the menu and toolbar share state.
        if self.toolbar is not None:
            tools_menu.addAction(self.toolbar.auto_segment_action)
            tools_menu.addAction(self.toolbar.convert_to_bbox_action)
        
        # View menu
        view_menu = menubar.addMenu("&View")
        
        toggle_sidebar = QAction("Toggle Sidebar", self)
        toggle_sidebar.setShortcut(QKeySequence("Ctrl+Shift+S"))
        toggle_sidebar.setCheckable(True)
        toggle_sidebar.setChecked(True)
        toggle_sidebar.toggled.connect(self.toggleSidebar)
        view_menu.addAction(toggle_sidebar)
        
        toggle_labels = QAction("Toggle Labels Panel", self)
        toggle_labels.setShortcut(QKeySequence("Ctrl+Shift+L"))
        toggle_labels.setCheckable(True)
        toggle_labels.setChecked(True)
        toggle_labels.toggled.connect(self.toggleLabelsPanel)
        view_menu.addAction(toggle_labels)
        
        view_menu.addSeparator()
        
        # Explicit navigation shortcuts: these work even with a shape selected,
        # where the plain arrow keys nudge instead.
        prev_image = QAction("&Previous Image", self)
        prev_image.setShortcut(QKeySequence("Alt+Left"))
        prev_image.setStatusTip("Open the previous image")
        prev_image.triggered.connect(lambda: self.navigateImage(-1))
        view_menu.addAction(prev_image)
        
        next_image = QAction("&Next Image", self)
        next_image.setShortcut(QKeySequence("Alt+Right"))
        next_image.setStatusTip("Open the next image")
        next_image.triggered.connect(lambda: self.navigateImage(1))
        view_menu.addAction(next_image)
        
        view_menu.addSeparator()
        
        zoom_in = QAction("Zoom &In", self)
        zoom_in.setShortcut(QKeySequence.ZoomIn)
        zoom_in.triggered.connect(lambda: self.canvas.zoomIn())
        view_menu.addAction(zoom_in)
        
        zoom_out = QAction("Zoom &Out", self)
        zoom_out.setShortcut(QKeySequence.ZoomOut)
        zoom_out.triggered.connect(lambda: self.canvas.zoomOut())
        view_menu.addAction(zoom_out)
        
        zoom_fit = QAction("Zoom to &Fit", self)
        zoom_fit.setShortcut(QKeySequence("Ctrl+0"))
        zoom_fit.triggered.connect(lambda: self.canvas.zoomFit())
        view_menu.addAction(zoom_fit)
        
        # Settings menu
        settings_menu = menubar.addMenu("&Settings")
        
        prefs_action = QAction("&Preferences...", self)
        prefs_action.setShortcut(QKeySequence("Ctrl+,"))
        prefs_action.triggered.connect(self.showSettings)
        settings_menu.addAction(prefs_action)
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        
        about_action = QAction("&About", self)
        about_action.triggered.connect(self.showAbout)
        help_menu.addAction(about_action)
    
    def returnToWelcome(self):
        """Prompt to save if dirty, then show welcome dialog."""
        self._flushAutosave()
        if self.annotations_dirty:
            reply = QMessageBox.question(
                self, "Unsaved Changes",
                "There are unsaved annotations. Save before returning to the welcome screen?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
            )
            if reply == QMessageBox.Save:
                self.saveAnnotation()
            elif reply == QMessageBox.Cancel:
                return
        
        self.showWelcomeDialog()

    def showWelcomeDialog(self):
        """Show welcome dialog to create/open project.

        The dialog is modal but does not hide its parent, so returning here
        from an open project used to leave the editor — toolbar, image grid,
        canvas and labels panel — painted around the welcome screen. Hide the
        window for the duration instead, which is what the startup path looks
        like already (``main.py`` shows the window only after this returns).
        """
        # False on startup: the window has not been shown yet, so there is
        # nothing to hide and ``main.py`` owns the first show().
        restore = self.isVisible()
        if restore:
            self.hide()

        welcome = WelcomeWindow(self)
        if welcome.exec() != QDialog.Accepted:
            # If user explicitly requested quit or if no project is loaded on startup, exit
            if getattr(welcome, 'quit_requested', False) or not self.current_project_id:
                app = QApplication.instance()
                if app:
                    app.quit()
                self.close()
            elif restore:
                self._restoreEditorWindow()
            return

        project_id = welcome.getSelectedProjectId()
        if project_id:
            # Load before showing again so the window never flashes the
            # project the user just left behind.
            self.loadProject(project_id)
            if restore:
                self._restoreEditorWindow()
        else:
            if not self.current_project_id:
                app = QApplication.instance()
                if app:
                    app.quit()
                self.close()

    def _restoreEditorWindow(self):
        """Bring the editor back after the welcome screen closes."""
        self.show()
        self.raise_()
        self.activateWindow()
    
    # Project management
    def newProject(self):
        """Create a new project."""
        dialog = ProjectDialog(self, mode="create")
        if dialog.exec():
            name = dialog.projectName()
            base_path = dialog.basePath()
            description = dialog.description()
            
            project_id = create_project(
                name, base_path, description, dialog.backupEnabled()
            )
            self.loadProject(project_id)
    
    def openProject(self):
        """Open existing project."""
        path = QFileDialog.getExistingDirectory(
            self, "Open Project", str(PROJECTS_DIR)
        )
        if path:
            projects = get_all_projects()
            for p in projects:
                if p['base_path'] == path:
                    self.loadProject(p['id'])
                    return
            
            QMessageBox.warning(self, "Not a Project", 
                              "The selected folder is not an AnnotationEngine project.")
    
    def loadProject(self, project_id: int):
        """Load a project."""
        project = get_project(project_id)
        if not project:
            QMessageBox.critical(self, "Error", "Project not found.")
            return
        
        self.current_project_id = project_id
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION} - {project['name']}")
        self.toolbar.setSshMode(bool(project.get('remote_host')))
        
        # Add to recent
        add_recent_project(project_id)
        self.loadRecentProjectsMenu()
        
        # Load images
        images = get_project_images(project_id)
        self._project_images = images
        self.sidebar.setImages(images)
        
        # Load persisted label metadata for this project.
        self._suspend_label_persistence = True
        try:
            self.label_list.setLabels(get_project_labels(project_id))
        finally:
            self._suspend_label_persistence = False
        self.canvas.setLabelColors(self.label_list.getLabelColors())
        self._label_counts = {}
        self._syncGridAnnotations()
        
        # Clear canvas
        self.canvas.clear()
        self.canvas.setTool(TOOL_NAMES[self.current_tool])
        self.current_image_id = None
        self.status_bar.setShapeCount(0)
        
        # Update UI
        self.toolbar.setProjectLoaded(True)
        self._applyProjectBackupState(project_id)
        self.zoom_widget.setEnabled(True)
        self.status_bar.setProject(project)
        
        self.projectLoaded.emit(project_id)
        
        # Reopen the image this project was last left on.
        self._restoreLastImage(images)
        self._updateEmptyProjectBanner()
        
        # Warm the auto-annotate device list off the UI thread: enumerating
        # devices imports torch (~1.2s), and the dialog should open instantly.
        self._prewarmAutoAnnotate()
    
    def _restoreLastImage(self, images: List[dict]):
        """Reopen the project's last viewed image, if it still exists."""
        if not images or not self.current_project_id:
            return
        last_id = get_last_image_id(self.current_project_id)
        known = {image['id'] for image in images}
        if last_id is not None and last_id in known:
            self.sidebar.setLastSeen(last_id)
            self.loadImage(last_id)
        else:
            # A stale id (deleted image) is ignored; the next load overwrites it.
            self.sidebar.setLastSeen(None)
    
    def _updateEmptyProjectBanner(self):
        """Show the Auto Annotate hint only for a project with no annotations."""
        if not self.current_project_id or not self._project_images:
            self.empty_project_banner.setVisible(False)
            return
        key = f"auto_annotate/empty_banner_dismissed/{self.current_project_id}"
        if bool(QSettings().value(key, False)):
            self.empty_project_banner.setVisible(False)
            return
        annotations = get_project_annotations(self.current_project_id)
        self.empty_project_banner.setVisible(not annotations)

    def _dismissEmptyProjectBanner(self):
        """Remember that the empty-project hint was dismissed."""
        if self.current_project_id:
            key = (
                "auto_annotate/empty_banner_dismissed/"
                f"{self.current_project_id}"
            )
            QSettings().setValue(key, True)
        self.empty_project_banner.setVisible(False)

    def _prewarmAutoAnnotate(self):
        """Prepare auto-annotate dependencies in the background.

        Runs once per session, with no dialogs or progress UI: the only cost
        paid is a background thread that finishes before the user opens the
        Auto Annotate menu.
        """
        if self._auto_annotate_warmed or self._prewarm_thread is not None:
            return
        self._auto_annotate_warmed = True
        
        from annotation_engine.services.device import prewarm_devices
        
        class _WarmWorker(QObject):
            finished = Signal()
            
            @Slot()
            def run(self):
                try:
                    prewarm_devices()
                except Exception as exc:  # never let warm-up break the app
                    logger.warning("Auto-annotate warm-up failed: %s", exc)
                finally:
                    self.finished.emit()
        
        thread = QThread(self)
        worker = _WarmWorker()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._onPrewarmFinished)
        self._prewarm_thread = thread
        self._prewarm_worker = worker
        thread.start()
    
    def _onPrewarmFinished(self):
        self._prewarm_thread = None
        self._prewarm_worker = None
    
    def closeProject(self):
        """Close current project."""
        self._flushAutosave()
        if self.annotations_dirty:
            reply = QMessageBox.question(
                self, "Unsaved Changes",
                "There are unsaved annotations. Save before closing?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
            )
            if reply == QMessageBox.Save:
                self.saveAnnotation()
            elif reply == QMessageBox.Cancel:
                return

        closing_project_id = self.current_project_id
        self.current_project_id = None
        self.current_image_id = None
        self._project_images = []
        self._closeAllSshClients()
        self._stopPrefetcher()
        # Materialised database images are disposable; drop them so app data
        # does not grow with every project the user opens.
        if closing_project_id:
            try:
                purge_cache(closing_project_id)
            except Exception:
                pass
        self.toolbar.setSshMode(False)
        self.sidebar.clear()
        self.canvas.clear()
        self._suspend_label_persistence = True
        try:
            self.label_list.clear()
        finally:
            self._suspend_label_persistence = False
        self.canvas.setLabelColors({})
        self.toolbar.setProjectLoaded(False)
        self.zoom_widget.setEnabled(False)
        self.status_bar.clearProject()
        self.empty_project_banner.setVisible(False)
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.showWelcomeDialog()
    
    # Image management
    def importImages(self):
        """Open import images dialog."""
        if not self.current_project_id:
            QMessageBox.warning(self, "No Project", "Please open a project first.")
            return
        
        dialog = ImportImagesDialog(self, self.current_project_id)
        if dialog.exec():
            self.refreshImageGrid()
    
    def importLabels(self):
        """Open import labels dialog."""
        if not self.current_project_id:
            QMessageBox.warning(self, "No Project", "Please open a project first.")
            return
        
        dialog = ImportLabelsDialog(self, self.current_project_id)
        if dialog.exec():
            self.refreshImageGrid()
            # Reflect imported annotations for the open image without
            # clobbering unsaved edits.
            if self.current_image_id and not self.annotations_dirty:
                annotation = get_annotation(self.current_image_id)
                shapes = annotation['data'].get('shapes', []) if annotation else []
                self.canvas.loadShapes(shapes)
                self._label_counts = {}
                self.syncLabelsFromShapes()
                self.annotations_dirty = False
    
    def refreshImageGrid(self):
        """Refresh the image grid."""
        if self.current_project_id:
            images = get_project_images(self.current_project_id)
            self._project_images = images
            self.sidebar.setImages(images)
            self._syncGridAnnotations()

    def _gridLabelMeta(self):
        """Return (colors, visibility) maps for the current label list."""
        colors = self.label_list.getLabelColors()
        visibility = {
            label: bool(data.get('visible', True))
            for label, data in self.label_list.labels.items()
        }
        return colors, visibility

    def _pushGridLabelMeta(self):
        """Push label colors/visibility into the grid (no annotation refetch)."""
        if not self.current_project_id:
            return
        colors, visibility = self._gridLabelMeta()
        self.sidebar.setAnnotationData(
            annotations=None,
            label_colors=colors,
            label_visibility=visibility,
        )

    def _syncGridAnnotations(self):
        """Reload saved annotations and label metadata into the grid overlays."""
        if not self.current_project_id:
            return
        annotations = get_project_annotations(self.current_project_id)
        colors, visibility = self._gridLabelMeta()
        self.sidebar.setAnnotationData(
            annotations=annotations,
            label_colors=colors,
            label_visibility=visibility,
        )
    
    # ------------------------------------------------------------------
    # SSH remote projects
    # ------------------------------------------------------------------
    def sshClientForProject(self, project_id: int) -> Optional[SSHClient]:
        """Return a connected SSH client for a remote project, cached per project."""
        project = get_project(project_id)
        if not project or not project.get('remote_host'):
            return None
        client = self._ssh_clients.get(project_id)
        if client is None:
            password, key_file = decode_secret(project.get('remote_secret') or '')
            client = SSHClient(
                project['remote_host'],
                project.get('remote_port') or 22,
                project.get('remote_user') or '',
                password,
                key_file,
            )
            client.connect()
            self._ssh_clients[project_id] = client
        return client

    def _newSshClient(self, project_id: int) -> Optional[SSHClient]:
        """Create a fresh, connected SSH client (for use on a worker thread).

        The prefetcher must not share the main-thread client: paramiko's
        ``SFTPClient`` is not thread-safe.
        """
        project = get_project(project_id)
        if not project or not project.get('remote_host'):
            return None
        password, key_file = decode_secret(project.get('remote_secret') or '')
        client = SSHClient(
            project['remote_host'],
            project.get('remote_port') or 22,
            project.get('remote_user') or '',
            password,
            key_file,
        )
        client.connect()
        return client

    def _closeAllSshClients(self):
        for client in self._ssh_clients.values():
            try:
                client.close()
            except Exception:
                pass
        self._ssh_clients.clear()

    def _remotePathFor(self, image: dict, project: dict) -> str:
        """Return the full remote path of an image for SFTP."""
        return posixpath.join(
            (project.get('remote_dir') or '').replace('\\', '/'),
            image['relative_path'].replace('\\', '/'),
        )

    def _prefetcherFor(self, project_id: int) -> ThumbnailPrefetcher:
        """Return the background thumbnail prefetcher for a remote project."""
        if self._prefetcher is not None and self._prefetch_project_id == project_id:
            return self._prefetcher
        self._stopPrefetcher()
        self._prefetcher = ThumbnailPrefetcher(
            lambda: self._newSshClient(project_id), parent=self
        )
        self._prefetcher.ready.connect(self._onThumbnailReady)
        self._prefetcher.failed.connect(self._onThumbnailFailed)
        self._prefetch_project_id = project_id
        return self._prefetcher

    def _stopPrefetcher(self):
        if self._prefetcher is not None:
            self._prefetcher.stop()
        self._prefetcher = None
        self._prefetch_project_id = None

    def _requestThumbnailPrefetch(self, image: dict) -> bool:
        """Enqueue a background fetch for a remote thumbnail (never blocks)."""
        project_id = image.get('project_id') or self.current_project_id
        project = get_project(project_id) if project_id else None
        if not project or not project.get('remote_host'):
            return False
        local_path = os.path.join(project['base_path'], image['relative_path'])
        if os.path.exists(local_path):
            return False
        prefetcher = self._prefetcherFor(project_id)
        return prefetcher.enqueue(
            image['id'], self._remotePathFor(image, project), local_path
        )

    def _backfillDimensions(self, image_id: int, width: int, height: int):
        """Store an image's real size once known (SSH imports start with NULL)."""
        if not width or not height:
            return
        image = get_image(image_id)
        if image and (not image.get('width') or not image.get('height')):
            update_image(image_id, width=width, height=height)

    def _onThumbnailReady(self, image_id: int, local_path: str,
                          width: int, height: int):
        self._backfillDimensions(image_id, width, height)
        if self.sidebar is not None:
            self.sidebar.invalidateThumbnail(image_id)

    def _onThumbnailFailed(self, image_id: int, error: str):
        logger.info("Thumbnail prefetch failed for image %s: %s", image_id, error)

    def _resolveImagePath(self, image: dict, project: dict) -> str:
        """Return the path a model or exporter should read for this image.

        Database-backed images have no file in the project, so the resolver
        materialises one in the scratch cache. Returns an empty string when the
        bytes are missing, which callers treat as "skip this image".
        """
        return resolve_image_path(image, project) or ''

    def ensure_local_image(self, image: dict) -> Optional[str]:
        """Return a local path for an image, fetching it from SSH on demand.

        Local projects are unchanged: the path is returned as-is. Remote
        projects fetch the file into the local cache the first time it is used.
        Database-backed images are materialised into the scratch cache.
        """
        project_id = image.get('project_id') or self.current_project_id
        project = get_project(project_id) if project_id else None
        if not project:
            return None
        if is_db_image(image):
            path = resolve_image_path(image, project)
            if path and os.path.exists(path):
                self._backfillFromFile(image, path)
            return path
        local_path = os.path.join(project['base_path'], image['relative_path'])
        if os.path.exists(local_path):
            self._backfillFromFile(image, local_path)
            return local_path
        if not project.get('remote_host'):
            return local_path  # local project: genuinely missing file

        # Route through the prefetcher so an in-flight thumbnail fetch is reused
        # and the SSH connection is never used from two threads at once.
        prefetcher = self._prefetcherFor(project_id)
        prefetcher.enqueue(
            image['id'], self._remotePathFor(image, project), local_path
        )
        if prefetcher.wait_for(image['id']) and os.path.exists(local_path):
            self._backfillFromFile(image, local_path)
            return local_path
        return None

    def _backfillFromFile(self, image: dict, local_path: str):
        """Fill in missing width/height for an already-downloaded image."""
        if image.get('width') and image.get('height'):
            return
        try:
            from PIL import Image

            with Image.open(local_path) as img:
                self._backfillDimensions(image['id'], img.width, img.height)
        except Exception:
            pass

    def connectSSH(self):
        """Connect to a remote server and open the created project."""
        dialog = SSHImportDialog(self)
        if dialog.exec() and dialog.project_id:
            self.loadProject(dialog.project_id)

    def syncToServer(self):
        """Upload changed annotations and a DB snapshot to the server.

        The transfer runs on a worker thread: pushing hundreds of label files
        used to block the event loop, and the OS would label the window "Not
        Responding" long before it finished.
        """
        if not self.current_project_id:
            return
        project = get_project(self.current_project_id)
        if not project or not project.get('remote_host'):
            QMessageBox.information(
                self, "Sync to Server",
                "This project is not an SSH/remote project.",
            )
            return
        if self._sync_job is not None:
            self.status_bar.showMessage("A sync is already running…", 3000)
            return

        # Persist whatever is still pending before deciding what changed.
        self._flushAutosave()
        project_id = self.current_project_id
        db_path = get_database().db_path

        def worker(progress_callback=None):
            return sync_project(
                project,
                # A fresh connection: paramiko's SFTP client is not thread
                # safe, so the cached main-thread client must not be shared.
                client_factory=lambda: self._newSshClient(project_id),
                db_path=db_path,
                progress_callback=progress_callback,
            )

        self._sync_job = self._runBackgroundJob(
            'sync', worker, self._onSyncFinished, self._onSyncFailed,
            title="Syncing to Server",
        )

    def _onSyncFinished(self, summary):
        """Report a completed sync without blocking on a modal dialog."""
        self._closeSyncProgress()
        if summary is None:
            return

        parts = [f"{summary.uploaded} uploaded"]
        if summary.skipped:
            parts.append(f"{summary.skipped} unchanged")
        if summary.db_uploaded:
            parts.append("database snapshot")
        elif summary.db_skipped:
            parts.append("database unchanged")
        if summary.failed:
            parts.append(f"{len(summary.failed)} failed")

        if not summary.changed and not summary.failed:
            message = f"Everything is up to date ({summary.skipped} file(s))"
        else:
            message = f"Synced in {summary.elapsed:.1f}s — " + ", ".join(parts)
        self.status_bar.showMessage(message, 8000)

        if summary.failed:
            preview = "\n".join(summary.failed[:10])
            more = ""
            if len(summary.failed) > 10:
                more = f"\n… and {len(summary.failed) - 10} more"
            QMessageBox.warning(
                self, "Sync Partially Completed",
                f"{summary.uploaded} file(s) uploaded, {len(summary.failed)} "
                f"could not be sent:\n\n{preview}{more}",
            )

    def _onSyncFailed(self, message: str):
        """Report a failed or cancelled sync."""
        self._closeSyncProgress()
        text = message or "Unknown error"
        if "cancel" in text.lower():
            self.status_bar.showMessage("Sync cancelled", 5000)
            return
        QMessageBox.critical(
            self, "Sync Failed", f"Could not sync to server:\n{text}"
        )

    def _closeSyncProgress(self):
        """Close the sync progress dialog, if one is open."""
        dialog = self._sync_progress
        self._sync_progress = None
        if dialog is not None:
            try:
                dialog.close()
            except RuntimeError:
                pass

    # Image management
    def onImageSelected(self, image_id: int):
        """Handle image selection from sidebar."""
        self.loadImage(image_id)
    
    def onImageDoubleClicked(self, image_id: int):
        """Handle image double-click."""
        self.loadImage(image_id)
    
    def onSelectionChanged(self, image_ids: List[int]):
        """Handle multi-selection change."""
        self.toolbar.setSelectionCount(len(image_ids))

    def setSelectImagesMode(self, enabled: bool):
        """Toggle click-to-select on the image grid."""
        self.sidebar.setSelectMode(enabled)
        if enabled:
            self.status_bar.showMessage(
                "Select images: click to add or remove, double-click to open",
                5000,
            )
        else:
            self.status_bar.showMessage("Select images off", 3000)

    # ------------------------------------------------------------------
    # Backup toggle (project-wide storage of images and label files)
    # ------------------------------------------------------------------
    def onBackupToggled(self, enabled: bool):
        """Move the project's images to match the new backup mode.

        Turning backup off copies image bytes into the database and then
        removes the files, so it is confirmed first. The move itself runs on a
        worker thread behind a progress dialog: a project can hold hundreds of
        megabytes, and blocking the UI thread would freeze the window.
        """
        if not self.current_project_id:
            return

        # One move at a time: a second run would iterate the same rows while
        # the first is still flipping them.
        if self._backup_job is not None:
            self.toolbar.setBackupEnabled(get_project_backup(self.current_project_id))
            return

        project = get_project(self.current_project_id)
        if not project:
            return

        remote = bool(project.get('remote_host'))
        if not enabled:
            image_count = len([
                img for img in get_project_images(self.current_project_id)
                if (img.get('storage') or 'file') != 'db'
            ])
            labels_dir = Path(project['base_path']) / 'labels'
            label_count = (
                len(list(labels_dir.glob('*.json')))
                if labels_dir.is_dir() else 0
            )
            if remote:
                detail = (
                    f"{label_count} label file(s) will be removed from the "
                    "project folder. Images stay on the server."
                )
            else:
                detail = (
                    f"{image_count} image file(s) and {label_count} label "
                    "file(s) will be removed from the project folder.\n\n"
                    "They are moved into the database first, so nothing is "
                    "lost, and enabling backup again restores them."
                )
            reply = QMessageBox.question(
                self, "Turn off backup?",
                f"{detail}\n\nContinue?",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if reply != QMessageBox.Yes:
                # Put the toggle back without triggering the handler again.
                self.toolbar.setBackupEnabled(True)
                return

        # Persist edits before their label files are rewritten or removed.
        self._flushAutosave()

        project_id = self.current_project_id
        self.toolbar.setBackupBusy(True)
        self.status_bar.showMessage(
            "Enabling backup…" if enabled else "Disabling backup…", 0
        )

        # Moving hundreds of megabytes needs visible progress, and it must not
        # be cancellable halfway: a cancel would leave the project in a mode
        # the toolbar no longer reflects.
        self._backup_progress = ProgressDialog(
            "Updating backup",
            "Restoring images…" if enabled else "Moving images into the database…",
            self,
        )
        self._backup_progress.cancel_btn.setVisible(False)
        self._backup_progress.setBusy("Preparing…")
        self._backup_progress.show()

        def worker(progress_callback=None):
            return apply_backup_mode(project_id, bool(enabled), progress_callback)

        def on_done(summary):
            self._backup_job = None
            self._closeBackupProgress()
            self.toolbar.setBackupBusy(False)
            # apply_backup_mode persists the project flag itself, so the
            # toolbar state, the stored value and the bytes always agree.
            # Any materialised copy is stale now that the bytes moved.
            purge_cache(project_id)
            self._reloadAfterBackupMove(project_id)

            parts = []
            if summary.moved:
                parts.append(
                    f"{summary.moved} image(s) "
                    + ("restored" if enabled else "moved into the database")
                )
            if summary.labels_written:
                parts.append(f"{summary.labels_written} label file(s) written")
            if summary.labels_removed:
                parts.append(f"{summary.labels_removed} label file(s) removed")
            if summary.reclaimed:
                parts.append("database compacted")
            if summary.failed:
                parts.append(f"{summary.failed} failed")
            message = ", ".join(parts) or "Nothing to move"
            self.status_bar.showMessage(
                ("Backup enabled — " if enabled else "Backup disabled — ")
                + message,
                8000,
            )
            if summary.errors:
                preview = "\n".join(summary.errors[:8])
                if len(summary.errors) > 8:
                    preview += f"\n… and {len(summary.errors) - 8} more"
                QMessageBox.warning(
                    self, "Backup", 
                    f"{message}\n\nSome items need attention:\n{preview}"
                )

        def on_error(message: str):
            self._backup_job = None
            self._closeBackupProgress()
            self.toolbar.setBackupBusy(False)
            self.toolbar.setBackupEnabled(not enabled)
            self.status_bar.showMessage("Backup change failed", 6000)
            QMessageBox.critical(
                self, "Backup Failed",
                f"The backup change did not complete:\n{message}\n\n"
                "No images were deleted."
            )

        self._backup_job = self._runBackgroundJob(
            'backup_toggle', worker, on_done, on_error,
            title="Updating backup",
        )

    def _closeBackupProgress(self):
        """Dismiss the move's progress window (idempotent)."""
        if self._backup_progress is not None:
            self._backup_progress.close()
            self._backup_progress = None

    def _reloadAfterBackupMove(self, project_id: int):
        """Refresh whatever the move changed: thumbnails and the open image."""
        if project_id != self.current_project_id:
            return
        self.refreshImageGrid()
        image_id = self.current_image_id
        if image_id:
            # The canvas holds a decoded pixmap, so the open image keeps
            # working either way; reloading only re-reads the new location.
            self.current_image_id = None
            self.loadImage(image_id)
        self._updateEmptyProjectBanner()

    def _applyProjectBackupState(self, project_id: int):
        """Seed the toolbar toggle from the project row."""
        self.toolbar.setBackupEnabled(get_project_backup(project_id))

    def loadImage(self, image_id: int):
        """Load image into canvas."""
        if self.current_image_id == image_id:
            return
        
        # Persist pending edits before the canvas switches images; otherwise a
        # queued autosave would write the old shapes into the new image.
        if self.annotations_dirty and self.current_image_id:
            self._autosave_timer.stop()
            self.saveAnnotation(silent=True)
        
        image = get_image(image_id)
        if not image:
            return
        
        image_path = self.ensure_local_image(image)
        if not image_path or not os.path.exists(image_path):
            _project = get_project(self.current_project_id)
            _remote = bool(_project and _project.get('remote_host'))
            QMessageBox.warning(
                self, "Error",
                "The image could not be loaded"
                + (" (remote fetch failed)." if _remote else "."),
            )
            return
        
        if self.canvas.loadImage(image_path):
            self.current_image_id = image_id
            
            # Load existing annotation
            annotation = get_annotation(image_id)
            shapes = annotation['data'].get('shapes', []) if annotation else []
            self.canvas.loadShapes(shapes)
            # Switching images is not a label edit: start the count baseline
            # fresh so the new image never prunes labels from the old one.
            self._label_counts = {}
            self.syncLabelsFromShapes()
            self.status_bar.setShapeCount(len(self.canvas.shapes))
            
            self.annotations_dirty = False
            self.imageSelected.emit(image_id)
            self.status_bar.setImage(image)
            self._updateWindowTitle(image_id)
            # Remember where the user left off so reopening the project lands
            # on the same image.
            set_last_image_id(self.current_project_id, image_id)
            self.sidebar.setLastSeen(image_id)
            self.sidebar.revealImage(image_id)
            # Focus the canvas so drawing and arrow-key nudging work straight
            # away, without needing a click on the image first.
            self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        else:
            QMessageBox.warning(self, "Error", "Failed to load image.")

    def _imageIndex(self, image_id: int) -> Optional[tuple]:
        """Return (index, total) for an image, or None when not found."""
        for i, image in enumerate(self._project_images, start=1):
            if image['id'] == image_id:
                return (i, len(self._project_images))
        return None

    def _updateWindowTitle(self, image_id: Optional[int] = None):
        """Refresh the title bar with the current image index, e.g. '2/98'."""
        if not self.current_project_id:
            self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
            return
        project = get_project(self.current_project_id)
        name = project['name'] if project else ""
        position = self._imageIndex(image_id) if image_id is not None else None
        if position:
            index, total = position
            self.setWindowTitle(
                f"{APP_NAME} v{APP_VERSION} - {name} - {index}/{total}"
            )
        else:
            self.setWindowTitle(f"{APP_NAME} v{APP_VERSION} - {name}")
    
    # Annotation handling
    def syncLabelsFromShapes(self):
        """Add any shape labels to the label list and refresh their counts."""
        shapes = self.canvas.getShapesData() if self.canvas else []
        previous_counts = dict(self._label_counts)
        self.label_list.syncFromShapes(shapes)

        counts: dict = {}
        for shape in shapes:
            label = shape.get('label') or ''
            if label:
                counts[label] = counts.get(label, 0) + 1
        self._label_counts = counts

        # A label whose last shape just disappeared is clutter: drop it, but
        # only when no other image still uses it.
        vacated = [
            label
            for label, before in previous_counts.items()
            if before > 0 and counts.get(label, 0) == 0
        ]
        if vacated:
            self._pruneVacatedLabels(vacated)

        self.canvas.setLabelColors(self.label_list.getLabelColors())
        self.canvas.applyLabelVisibilities(
            {
                label: bool(data.get('visible', True))
                for label, data in self.label_list.labels.items()
            }
        )
        self.status_bar.setShapeCount(len(shapes))
        self._pushGridLabelMeta()

    def _pruneVacatedLabels(self, labels: List[str]):
        """Remove label categories that no shape in any image uses anymore."""
        if not self.current_project_id:
            return
        for label in labels:
            if label not in self.label_list.labels:
                continue
            if self.label_list.labelCount(label) > 0:
                continue
            if label_in_use(
                self.current_project_id,
                label,
                exclude_image_id=self.current_image_id,
            ):
                continue
            self.label_list.removeLabel(label)
    
    def onShapeCreated(self, shape_data: dict):
        self._markDirty()
        self.syncLabelsFromShapes()
        self._maybeAutoSegment(shape_data)
    
    def onShapeModified(self, shape_data: dict):
        self._markDirty()
        self.syncLabelsFromShapes()
    
    def onShapeDeleted(self, shape_index: int):
        self._markDirty()
        self.syncLabelsFromShapes()
    
    def onCanvasSelectionChanged(self, selected_indices: List[int]):
        shapes = self.canvas.getShapesData() if self.canvas else []
        selected_labels = [
            shapes[i].get('label')
            for i in selected_indices
            if 0 <= i < len(shapes) and shapes[i].get('label')
        ]
        self.label_list.setSelectedLabels(selected_labels)
        self.status_bar.setShapeCount(len(shapes))
        self.toolbar.setDeleteEnabled(bool(selected_indices))
        self._refreshConvertToBBoxState()
    
    def onLabelSelected(self, label: str):
        self.canvas.setSelectedLabel(label)
    
    def onLabelVisibilityChanged(self, label: str, visible: bool):
        self.canvas.setLabelVisibility(label, visible)
        self._pushGridLabelMeta()

    def onLabelColorChanged(self, label: str, color: str):
        self.canvas.setLabelColors(self.label_list.getLabelColors())
        self._pushGridLabelMeta()

    def onCanvasMouseMoved(self, pos):
        self.status_bar.setCoordinates(pos.x(), pos.y())

    # ------------------------------------------------------------------
    # Image navigation
    # ------------------------------------------------------------------
    def eventFilter(self, obj, event):
        """Let Left/Right switch images when nothing is selected.

        Installed on the QApplication rather than the canvas: Qt only delivers
        key events to the focused widget, and the canvas is not focused until
        the user clicks it. Filtering at application level keeps navigation
        working wherever focus happens to be, while the guards below leave the
        keys alone in widgets that need them.
        """
        if event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                if event.modifiers() not in (
                    Qt.KeyboardModifier.NoModifier,
                    Qt.KeyboardModifier.KeypadModifier,
                ):
                    return super().eventFilter(obj, event)
                # Check the focused widget, not `obj`: an unhandled key
                # propagates up the parent chain, so `obj` can be an ancestor
                # even though the key was pressed in a combo or text field.
                target = QApplication.focusWidget() or obj
                if self._widgetNeedsArrowKeys(target):
                    return super().eventFilter(obj, event)
                if QApplication.activeModalWidget() is not None:
                    return super().eventFilter(obj, event)
                if self._canvasAllowsArrowNavigation():
                    step = -1 if event.key() == Qt.Key.Key_Left else 1
                    self.navigateImage(step)
                    return True
        return super().eventFilter(obj, event)

    def _widgetNeedsArrowKeys(self, widget) -> bool:
        """Whether a focused widget uses the arrow keys itself.

        Text entry needs them for the caret, spin boxes and combos to change
        value, and item views to move their selection. The image grid is the
        deliberate exception: arrowing through it should open the image.
        """
        if isinstance(
            widget, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox)
        ):
            return True
        if isinstance(widget, QAbstractItemView):
            grid_view = getattr(getattr(self, "sidebar", None), "image_grid", None)
            return widget is not getattr(grid_view, "list_view", None)
        return False

    def _canvasAllowsArrowNavigation(self) -> bool:
        """Whether arrow keys should switch images instead of nudging."""
        if not self.current_project_id:
            return False
        if getattr(self.canvas, "is_drawing", False):
            return False
        selected = getattr(self.canvas, "selected_shapes", None) or []
        return not selected

    def navigateImage(self, step: int):
        """Open the previous/next image in the grid's visible order.

        Three states matter, and they are easy to conflate:

        * nothing open yet -> step opens the first (or last) visible image;
        * the open image is visible -> step moves through the visible set;
        * the open image is *hidden* by a filter (e.g. "Has labels" while an
          unlabelled image is open) -> step must continue from that image's
          place in the full project order and land on the nearest visible
          image in that direction. Without this, both arrows fell through to
          the "nothing open" branch, so Right jumped to the first image while
          Left jumped to the last.
        """
        if not self.current_project_id or not step:
            return
        ids = self.sidebar.visibleImageIds()
        if not ids:
            return

        if self.current_image_id in ids:
            index = ids.index(self.current_image_id) + step
        elif self.current_image_id is None:
            # Nothing open yet: step opens the first (or last) image.
            index = 0 if step > 0 else len(ids) - 1
        else:
            # The open image exists but the active filter hides it. Walk the
            # unfiltered project order from its position until a visible image
            # turns up, mirroring the clamping of the in-set case.
            order = [image['id'] for image in self._project_images]
            if self.current_image_id not in order:
                index = 0 if step > 0 else len(ids) - 1
            else:
                visible = set(ids)
                position = order.index(self.current_image_id)
                while True:
                    position += step
                    if not 0 <= position < len(order):
                        return
                    if order[position] in visible:
                        break
                index = ids.index(order[position])

        if not 0 <= index < len(ids):
            return
        self.loadImage(ids[index])

    def onCanvasShapesChanged(self):
        """Refresh the UI after a canvas-initiated shape edit."""
        if self.current_image_id:
            self._afterShapeHistoryChange()
        else:
            self.syncLabelsFromShapes()
        self._refreshConvertToBBoxState()

    def _saveProjectLabels(self):
        """Persist the current label metadata for the active project."""
        if self._suspend_label_persistence or not self.current_project_id:
            return
        save_project_labels(
            self.current_project_id, self.label_list.getLabelState()
        )

    def onLabelRename(self, old_label: str):
        """Rename a label category, optionally across the whole project."""
        dialog = RenameLabelDialog(
            self,
            old_label=old_label,
            existing_labels=self.label_list.getLabels(),
            allow_scope=True,
            has_current_image=bool(self.current_image_id),
        )
        if not dialog.exec():
            return

        new_label = dialog.newLabel()
        if not new_label or new_label == old_label:
            return

        scope = dialog.scope()
        target_exists = new_label in self.label_list.getLabels()
        old_color = self.label_list.labelColor(old_label)

        # Does another image still need the old category? Renaming only this
        # image must not take the category (and its color) away from them.
        old_used_elsewhere = bool(
            self.current_project_id
            and label_in_use(
                self.current_project_id,
                old_label,
                exclude_image_id=self.current_image_id,
            )
        )

        # Register the new label first so the shape refresh that follows reuses
        # the intended color instead of a palette fallback.
        if not target_exists:
            self.label_list.addLabel(new_label, color=old_color)

        if scope == "project" and self.current_project_id:
            rename_label_in_project(
                self.current_project_id, old_label, new_label
            )
            self.canvas.renameLabelCategory(old_label, new_label)
            self.label_list.renameLabel(old_label, new_label)
        else:
            if self.current_image_id:
                self.canvas.renameLabelCategory(old_label, new_label)
            if not old_used_elsewhere:
                self.label_list.renameLabel(old_label, new_label)

        self._saveProjectLabels()
        self.syncLabelsFromShapes()

    def onLabelSelectShapes(self, label: str):
        self.canvas.selectShapesByLabel(label)

    def onLabelRotateObb(self, label: str, degrees: int):
        """Turn a label's oriented-box arrows; the rectangle stays put."""
        if not label or not self.canvas:
            return
        count = self.canvas.rotateObbDirectionByLabel(label, degrees)
        if not count:
            self.status_bar.showMessage(
                f"{label}: no oriented boxes to rotate", 3000
            )
            return
        self._afterShapeHistoryChange()
        arrow = "clockwise" if degrees > 0 else "anticlockwise"
        self.status_bar.showMessage(
            f"{label}: turned {count} box arrow(s) {arrow} 90°", 4000
        )

    def _selectCanvasShape(self, index: int) -> bool:
        """Select one shape by index; False when it no longer exists."""
        if not self.canvas or not (0 <= index < len(self.canvas.shapes)):
            return False
        try:
            self.canvas.select_shapes(shapes=[self.canvas.shapes[index]])
        except (AttributeError, TypeError):
            self.canvas.selected_shapes = [self.canvas.shapes[index]]
        self.canvas.update()
        return True

    def onInstanceClicked(self, index: int):
        """Select a single shape instance (a layer of a label) on the canvas."""
        self._selectCanvasShape(index)

    def onInstanceDelete(self, index: int):
        """Delete a single shape instance (a layer of a label)."""
        if not self._selectCanvasShape(index):
            return
        self.canvas.deleteSelected()

    def onInstanceRename(self, index: int):
        """Rename the label of one layer, leaving its siblings untouched."""
        if not self._selectCanvasShape(index):
            return
        shape = self.canvas.shapes[index]
        old_label = getattr(shape, 'label', '') or ''
        dialog = RenameLabelDialog(
            self,
            old_label=old_label,
            existing_labels=self.label_list.getLabels(),
            allow_scope=False,
            title="Rename Shape Label",
        )
        if not dialog.exec():
            return
        new_label = dialog.newLabel()
        if not new_label or new_label == old_label:
            return
        # Renaming to a label used elsewhere merges into it, exactly like the
        # category-wide rename does.
        self.canvas.renameSelectedShapesLabel(new_label)

    def onInstanceDuplicate(self, index: int):
        """Duplicate one layer."""
        if self._selectCanvasShape(index):
            self.canvas.duplicateSelectedShapes()

    def onInstanceCopy(self, index: int):
        """Copy one layer to the canvas clipboard."""
        if not self._selectCanvasShape(index):
            return
        count = self.canvas.copySelectedShapes()
        if count:
            self.status_bar.showMessage(f"Copied {count} shape(s)", 3000)

    def onInstanceConvert(self, index: int, target: str):
        """Convert one layer to another shape type."""
        if not self._selectCanvasShape(index):
            return
        if self.canvas.convertSelectedShapes(target):
            name = "bounding box" if target == 'rectangle' else target
            self.status_bar.showMessage(f"Converted to {name}", 4000)

    def onInstanceReorder(self, index: int, where: str):
        """Move one layer to the front or back of the stack."""
        if not self._selectCanvasShape(index):
            return
        to_front = where == 'front'
        if self.canvas.reorderSelectedShapes(to_front=to_front):
            self.status_bar.showMessage(
                "Moved layer to front" if to_front else "Moved layer to back",
                3000,
            )

    def onLabelDeleteShapes(self, label: str):
        if self.canvas.deleteShapesByLabel(label):
            self.label_list.removeLabel(label)
            self._afterShapeHistoryChange()

    def onLabelRemove(self, label: str):
        count = self.label_list.labelCount(label)
        if count > 0:
            reply = QMessageBox.question(
                self, "Remove Label",
                f"'{label}' is used by {count} shape(s).\n"
                "Delete those shapes and remove the label?",
                QMessageBox.Yes | QMessageBox.Cancel,
            )
            if reply != QMessageBox.Yes:
                return
            if not self.canvas.deleteShapesByLabel(label):
                return
        self.label_list.removeLabel(label)
        self._afterShapeHistoryChange()
    
    def onZoomChanged(self, zoom: float):
        self.zoom_widget.setZoom(zoom)
        self.status_bar.setZoom(zoom)
    
    def saveAnnotation(self, silent: bool = True):
        """Persist the current image's shapes to the database and label file.

        Autosave calls this with ``silent`` so routine edits do not flash a
        status message on every change.
        """
        if not self.current_image_id or not self.current_project_id:
            return
        
        shapes = self.canvas.getShapesData()
        image = get_image(self.current_image_id)
        if not image:
            return
        
        annotation_data = build_labelme_payload(
            shapes=shapes,
            image_path=self._labelImagePath(image),
            image_width=image['width'] or 0,
            image_height=image['height'] or 0,
        )
        
        save_annotation(self.current_image_id, annotation_data)
        update_image(self.current_image_id, has_annotation=1)
        self._writeLabelFile(image, annotation_data)
        self.annotations_dirty = False
        self.syncLabelsFromShapes()
        self._syncGridAnnotations()
        self._updateEmptyProjectBanner()
        if (
            not silent
            and self._reference_return_image_id == self.current_image_id
            and shapes
        ):
            # The user pressed Ctrl+S after annotating a reference: take them
            # back to the pipeline they started from.
            image_id = self.current_image_id
            self._reference_return_image_id = None
            QTimer.singleShot(
                0,
                lambda: self.showAutoAnnotate(
                    initial_tab="keypoints",
                    reference_image_id=image_id,
                ),
            )
        if not silent:
            self.status_bar.showMessage("Annotation saved", 2000)
    
    def _labelImagePath(self, image: dict) -> str:
        """Return the image path LabelMe should store in the label file.

        LabelMe resolves ``imagePath`` relative to the label file, and label
        files live in ``<project>/labels``, so the sibling images directory is
        reached with ``../images/<name>``.

        A database-backed image has no file in the project, so it is stored by
        filename alone rather than as a ``../images/...`` path that would not
        exist.
        """
        if is_db_image(image):
            return image.get('filename') or ''
        relative = (image.get('relative_path') or image.get('filename') or '').replace('\\', '/')
        return f"../{relative}" if relative else (image.get('filename') or '')
    
    def _labelFilePath(self, image: dict) -> Optional[Path]:
        """Return ``<project>/labels/<image stem>.json`` for an image."""
        project = get_project(self.current_project_id)
        if not project:
            return None
        filename = image.get('filename') or ''
        if not filename:
            return None
        return Path(project['base_path']) / 'labels' / f"{Path(filename).stem}.json"
    
    def _writeLabelFile(self, image: dict, payload: dict):
        """Mirror the annotation to a standard LabelMe JSON file.

        Skipped when the project stores labels only in the database; the
        toolbar's Backup toggle owns that choice.
        """
        if self.current_project_id and not get_project_backup(self.current_project_id):
            return
        label_path = self._labelFilePath(image)
        if label_path is not None:
            write_labelme_json(payload, label_path)
    
    def _markDirty(self):
        """Flag the annotation as changed and schedule an autosave."""
        if not self.current_image_id:
            return
        self.annotations_dirty = True
        # A zero interval means the user disabled autosave; edits are then only
        # written on an explicit save, an image switch or on close.
        if not self._suspend_autosave and self._autosave_interval_ms() > 0:
            self._autosave_timer.start()

    def _autosave_interval_ms(self) -> int:
        """The configured autosave delay in milliseconds (0 = disabled)."""
        try:
            seconds = int(QSettings().value("auto_save", 30, type=int))
        except (TypeError, ValueError):
            seconds = 30
        return max(0, seconds) * 1000

    def _applyAutosaveInterval(self):
        """Pick up a changed autosave interval from the settings dialog."""
        if self._autosave_timer is None:
            return
        self._autosave_timer.setInterval(self._autosave_interval_ms())
        if self._autosave_interval_ms() == 0:
            self._autosave_timer.stop()
    
    def _flushAutosave(self):
        """Persist pending edits now, if any."""
        self._autosave_timer.stop()
        if self.annotations_dirty:
            self.saveAnnotation(silent=True)
    
    def _afterShapeHistoryChange(self):
        """Refresh UI state after an undo/redo or bulk label deletion."""
        if not self.current_image_id:
            return
        self._markDirty()
        self.syncLabelsFromShapes()
        self.status_bar.setShapeCount(len(self.canvas.shapes))

    def undo(self):
        if self.canvas and self.canvas.undo():
            self._afterShapeHistoryChange()
    
    def redo(self):
        if self.canvas and self.canvas.redo():
            self._afterShapeHistoryChange()
    
    def deleteSelected(self):
        if self.canvas:
            self.canvas.deleteSelected()
    
    def selectAll(self):
        if self.canvas:
            self.canvas.selectAll()
    
    def setTool(self, tool_name: str):
        if tool_name not in TOOL_NAMES:
            return
        
        self.current_tool = tool_name
        self.canvas.setTool(TOOL_NAMES[tool_name])
        
        # Update toolbar button states
        for t in TOOL_NAMES:
            action = getattr(self, f"tool_{t}_action", None)
            if action:
                action.setChecked(t == tool_name)
        
        self.toolbar.setTool(tool_name)
        self.toolChanged.emit(tool_name)
    
    # Auto-annotate
    def showAutoAnnotate(
        self, checked=False, *, initial_tab=None, reference_image_id=None
    ):
        if not self.current_project_id:
            QMessageBox.warning(self, "No Project", "Please open a project first.")
            return
        
        selected_images = self.sidebar.getSelectedImageIds()

        references = list_reference_candidates(self.current_project_id)
        annotations = get_project_annotations(self.current_project_id)

        dialog = AutoAnnotateDialog(
            self,
            self.current_project_id,
            selected_images,
            labels=self._autoAnnotateLabels(),
            annotated_count=len(annotations),
            reference_candidates=references,
            initial_tab=initial_tab,
            reference_image_id=reference_image_id,
        )
        dialog.runMobileSAM.connect(self.runMobileSam)
        dialog.downloadMobileSAM.connect(self.downloadMobileSamModel)
        dialog.runYolo.connect(self.runYolo)
        dialog.loadYoloModel.connect(self.loadYoloModel)
        dialog.downloadYoloModel.connect(self.downloadYoloModel)
        dialog.runYoloe.connect(self.runYoloe)
        dialog.downloadYoloeModel.connect(self.downloadYoloeModel)
        dialog.downloadYoloeTextEncoder.connect(self.downloadYoloeTextEncoder)
        dialog.runGroundingDINO.connect(self.runGroundingDINO)
        dialog.runPromptObb.connect(self.runPromptObb)
        dialog.runKeypoints.connect(self.runKeypoints)
        dialog.annotateReference.connect(self._requestReferenceAnnotation)
        self._auto_annotate_dialog = dialog
        self._pending_reference_image_id = None
        try:
            dialog.exec()
        finally:
            self._auto_annotate_dialog = None

        if self._pending_reference_image_id is not None:
            image_id = self._pending_reference_image_id
            self._pending_reference_image_id = None
            self._startReferenceAnnotation(image_id)

    def _requestReferenceAnnotation(self, image_id: int):
        """Close the dialog so the selected image can be annotated."""
        self._pending_reference_image_id = int(image_id)
        dialog = self._auto_annotate_dialog
        if dialog is not None:
            dialog.reject()

    def _startReferenceAnnotation(self, image_id: int):
        """Open a reference image with the normal drawing tools."""
        self.loadImage(int(image_id))
        self.setTool("bbox")
        self._reference_return_image_id = int(image_id)
        self.status_bar.showMessage(
            "Draw the reference object and its keypoints, then press Ctrl+S "
            "to return to Auto Annotate.",
            15000,
        )

    def _autoAnnotateLabels(self) -> List[str]:
        """Labels offered to the auto-annotate dialogs, in sidebar order."""
        labels = list(self.label_list.getLabels()) if self.label_list else []
        if labels or not self.current_project_id:
            return labels
        return [row['name'] for row in get_project_labels(self.current_project_id)]

    # ------------------------------------------------------------------
    # Auto-annotate image scope
    # ------------------------------------------------------------------
    def _resolveScopeImageIds(
        self,
        scope: str,
        selected_ids=None,
        exclude_ids=(),
    ) -> List[int]:
        """Return the image ids an auto-annotate run should touch.

        ``selected_ids`` is the grid selection captured when the dialog
        opened.  Ids outside the current project are ignored, so a stale
        dialog cannot write into another project.
        """
        scope = scope or 'current'
        excluded = {int(i) for i in (exclude_ids or [])}

        if scope == 'all':
            ids = [img['id'] for img in get_project_images(self.current_project_id)]
        elif scope == 'selected':
            project_ids = {
                img['id'] for img in get_project_images(self.current_project_id)
            }
            ids = [
                int(i) for i in (selected_ids or [])
                if int(i) in project_ids
            ]
        else:
            ids = [self.current_image_id] if self.current_image_id else []

        return [image_id for image_id in ids if image_id not in excluded]

    def _warnEmptyScope(self, scope: str, engine: str):
        """Explain why a scope produced no images to process."""
        if scope == 'selected':
            QMessageBox.warning(
                self, engine, "Select at least one image in the sidebar first."
            )
        elif scope == 'all':
            QMessageBox.warning(self, engine, "This project has no images.")
        else:
            QMessageBox.warning(
                self, "No Image", f"Open an image before running {engine}."
            )

    # ------------------------------------------------------------------
    # MobileSAM
    # ------------------------------------------------------------------
    def mobileSamService(self, device: str = None) -> MobileSAMService:
        """Return the shared MobileSAM service, creating it on first use.

        A changed device preference replaces the service, since the device is
        resolved once at construction.
        """
        from annotation_engine.services.device import DEVICE_AUTO

        wanted = device or DEVICE_AUTO
        if (
            self._mobile_sam is None
            or getattr(self._mobile_sam, "device_preference", None) != wanted
        ):
            if self._mobile_sam is not None:
                self._mobile_sam.unload()
            self._mobile_sam = MobileSAMService(device=wanted)
        return self._mobile_sam

    def downloadMobileSamModel(self):
        """Download the MobileSAM checkpoint into the models directory."""
        dialog = self._auto_annotate_dialog

        def worker(progress_callback=None):
            return str(download_mobile_sam(progress_callback=progress_callback))

        def on_done(path: str):
            if dialog is not None:
                dialog.refreshModelStatus()
                dialog.setProgress(100, "MobileSAM model ready")
            self.status_bar.showMessage(f"MobileSAM model saved to {path}", 5000)

        def on_error(message: str):
            if dialog is not None:
                dialog.setProgress(0, "Download failed")
            QMessageBox.critical(
                self, "Download Failed",
                f"Could not download the MobileSAM model:\n{message}"
            )

        self._runBackgroundJob(
            'mobile_sam_download', worker, on_done, on_error,
            title="Downloading MobileSAM",
        )

    def runMobileSam(self, options: dict):
        """Segment boxes with MobileSAM, in the background."""
        if not self.current_project_id:
            return

        label = options.get('label')
        labels = options.get('labels')
        if labels is None:
            # Older callers passed a single label (or the all-labels sentinel).
            labels = [] if label in (None, '', '__all__') else [label]
        labels = [name for name in labels if name]
        source = options.get('source') or 'existing'
        device = options.get('device') or 'auto'
        remove_boxes = bool(options.get('remove_boxes'))

        if source == 'existing':
            if not self.current_image_id:
                QMessageBox.warning(
                    self, "No Image", "Open an image before running MobileSAM."
                )
                return
            image_ids = [self.current_image_id]
        elif source == 'selected':
            image_ids = self._resolveScopeImageIds(
                'selected', options.get('image_ids')
            )
            if not image_ids:
                self._warnEmptyScope('selected', "MobileSAM")
                return
        else:
            # "All annotated images" means exactly that. The dialog's selection
            # holds whatever the user clicked to open an image, so it cannot be
            # used to decide the scope.
            image_ids = list(
                get_project_annotations(self.current_project_id).keys()
            )

        # Persist in-flight edits first: the boxes are read from saved data.
        self._flushAutosave()

        tasks = []
        skipped = 0
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            project = get_project(self.current_project_id)
            if not project:
                return
            image_path = self._resolveImagePath(image, project)
            if not image_path:
                skipped += 1
                continue

            annotation = get_annotation(image_id)
            shapes = annotation['data'].get('shapes', []) if annotation else []
            matched = [
                (index, shape) for index, shape in enumerate(shapes)
                if self._boxMatchesLabels(shape, labels)
            ]
            prompts = []
            for _, shape in matched:
                box = self._shapeBox(shape)
                if box is not None:
                    prompts.append({
                        'box': box,
                        'label': shape.get('label') or 'object',
                        'removable': (shape.get('shape_type') or '') == 'rectangle',
                        'shape': shape,
                    })
            if not prompts:
                skipped += 1
                continue
            tasks.append({
                'image_id': image_id,
                'image_path': image_path,
                'prompts': prompts,
                'shapes': shapes,
            })

        if not tasks:
            QMessageBox.information(
                self, "MobileSAM",
                "No rectangles matched. Draw bounding boxes first, or tick "
                "the labels you want to segment."
            )
            return

        min_score = float(options.get('iou_threshold') or 0.0)
        # A single ticked label names the output; otherwise each mask keeps the
        # label of the box that prompted it.
        fallback_label = labels[0] if len(labels) == 1 else None

        def worker(progress_callback=None):
            service = self.mobileSamService(device)
            results = {}
            skipped_boxes = []
            total = len(tasks)
            for index, task in enumerate(tasks):
                def report(percent, message, _i=index):
                    overall = int(((_i + percent / 100) / total) * 100)
                    progress_callback(overall, message)

                # Each mask keeps the label of the box that prompted it, so an
                # all-labels run still produces per-class shapes.
                entries = service.segment_labeled(
                    task['image_path'],
                    [prompt['box'] for prompt in task['prompts']],
                    [prompt['label'] for prompt in task['prompts']],
                    report,
                    min_score=min_score,
                )
                results[task['image_id']] = entries
                for missing in getattr(service, 'last_skipped_labels', []):
                    skipped_boxes.append((task['image_id'], missing))
            return {
                'results': results,
                'label': fallback_label,
                'tasks': tasks,
                'device': service.device_description,
                'skipped_boxes': skipped_boxes,
            }

        def on_done(result: dict):
            self._applyMobileSamResult(result, remove_boxes=remove_boxes)
            for image_id, missing in result.get('skipped_boxes') or []:
                logger.info(
                    "MobileSAM skipped a box on image %s (label %r): "
                    "no mask above the confidence floor",
                    image_id, missing,
                )
            if skipped:
                self.status_bar.showMessage(
                    f"MobileSAM finished; {skipped} image(s) had no matching boxes",
                    4000,
                )

        def on_error(message: str):
            QMessageBox.critical(
                self, "MobileSAM Failed", f"Segmentation failed:\n{message}"
            )

        self._mobile_sam_job = self._runBackgroundJob(
            'mobile_sam', worker, on_done, on_error,
            title="Running MobileSAM",
        )

    @staticmethod
    def _shapeBox(shape: dict) -> Optional[List[float]]:
        """Return a shape's bounding box as ``[x1, y1, x2, y2]``."""
        points = shape.get('points') or []
        if not points:
            return None
        xs = [p[0] for p in points if len(p) >= 2]
        ys = [p[1] for p in points if len(p) >= 2]
        if not xs or not ys:
            return None
        return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]

    @staticmethod
    def _boxMatchesLabels(shape: dict, labels: Optional[List[str]]) -> bool:
        """Whether a shape should prompt MobileSAM for the chosen labels.

        Only rectangles qualify. MobileSAM is box-prompted, and a generated
        polygon must never feed back in as a prompt: doing so re-segments it
        on every run and multiplies the shape count.
        """
        if (shape.get('shape_type') or '') != 'rectangle':
            return False
        if not labels:
            return True
        return (shape.get('label') or '') in set(labels)

    def _applyMobileSamResult(self, result: dict, *, remove_boxes: bool = False):
        """Add the generated polygons to each image, dropping their prompts."""
        results = result.get('results') or {}
        tasks = {task['image_id']: task for task in (result.get('tasks') or [])}
        fallback_label = result.get('label')
        added = 0
        removed = 0
        duplicates = 0
        others_changed = False

        for image_id, entries in results.items():
            if not entries:
                continue
            image = get_image(image_id)
            if not image:
                continue

            task = tasks.get(image_id) or {}
            source_shapes = list(task.get('shapes') or [])
            prompts = task.get('prompts') or []

            # Which prompts actually produced a mask, identified by identity of
            # the box rather than list position, so a concurrent edit cannot
            # make us delete the wrong shape.
            used = set()
            for prompt_index, _label, _polygon in entries:
                if 0 <= prompt_index < len(prompts):
                    used.add(prompt_index)

            if remove_boxes:
                # Only rectangles: a hand-drawn polygon may carry detail the
                # mask does not reproduce.
                doomed = [
                    id(prompts[i]['shape'])
                    for i in used
                    if prompts[i].get('removable')
                ]
                kept = [s for s in source_shapes if id(s) not in doomed]
                removed += len(source_shapes) - len(kept)
                source_shapes = kept

            new_shapes = list(source_shapes)
            skipped_duplicates = 0
            for _index, label, polygon in entries:
                final_label = label or fallback_label or 'object'
                if self._hasEquivalentPolygon(new_shapes, final_label, polygon):
                    # Already segmented: re-adding it would duplicate the shape
                    # every time the user re-runs with boxes kept.
                    skipped_duplicates += 1
                    continue
                new_shapes.append({
                    'label': final_label,
                    'points': polygon,
                    'group_id': None,
                    'description': '',
                    'shape_type': 'polygon',
                    'flags': {},
                    'mask': None,
                })
                added += 1

            duplicates += skipped_duplicates

            if image_id == self.current_image_id:
                # applyShapes keeps the undo history, so both the new masks and
                # the removed prompts can be undone with Ctrl+Z.
                self.canvas.applyShapes(new_shapes)
            else:
                self._saveShapesForImage(image, new_shapes)
                others_changed = True

        if others_changed:
            # Other images were written straight to the database; refresh the
            # grid so their thumbnails stop showing stale annotations.
            self._syncGridAnnotations()

        device = result.get('device')
        suffix = f" on {device}" if device else ""
        skipped_boxes = len(result.get('skipped_boxes') or [])
        if added:
            detail = f"MobileSAM added {added} shape(s){suffix}"
            if removed:
                detail += f", removed {removed} box(es)"
            if duplicates:
                detail += f", skipped {duplicates} already-segmented box(es)"
            if skipped_boxes:
                detail += f"; {skipped_boxes} box(es) had no usable mask"
            self.status_bar.showMessage(detail, 6000)
        elif duplicates:
            self.status_bar.showMessage(
                f"MobileSAM skipped {duplicates} already-segmented box(es)",
                5000,
            )
        else:
            message = "MobileSAM produced no usable masks"
            if skipped_boxes:
                message += f" ({skipped_boxes} box(es) below the confidence floor)"
            self.status_bar.showMessage(message, 5000)

    # Tolerance in pixels when deciding two masks are the same shape.
    POLYGON_MATCH_TOLERANCE = 2.0

    @classmethod
    def _hasEquivalentPolygon(cls, shapes: List[dict], label: str,
                              polygon: List[List[float]]) -> bool:
        """Whether ``shapes`` already holds this polygon under this label.

        MobileSAM is deterministic, so a re-run over the same box reproduces
        the same outline; comparing bounds is enough to spot it. The small
        tolerance absorbs float noise without merging genuinely distinct masks.
        """
        new_bounds = cls._polygonBounds(polygon)
        if new_bounds is None:
            return False
        for shape in shapes:
            if (shape.get('shape_type') or '') != 'polygon':
                continue
            if (shape.get('label') or '') != label:
                continue
            bounds = cls._polygonBounds(shape.get('points') or [])
            if bounds is None:
                continue
            if all(
                abs(a - b) <= cls.POLYGON_MATCH_TOLERANCE
                for a, b in zip(bounds, new_bounds)
            ):
                return True
        return False

    @staticmethod
    def _polygonBounds(points: List) -> Optional[List[float]]:
        """Return ``[min_x, min_y, max_x, max_y]`` for a point list."""
        coords = [
            (float(p[0]), float(p[1]))
            for p in (points or [])
            if len(p) >= 2
        ]
        if not coords:
            return None
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        return [min(xs), min(ys), max(xs), max(ys)]

    def _saveShapesForImage(self, image: dict, shapes: List[dict]):
        """Persist shapes for an image that is not currently open."""
        payload = build_labelme_payload(
            shapes=shapes,
            image_path=self._labelImagePath(image),
            image_width=image['width'] or 0,
            image_height=image['height'] or 0,
        )
        save_annotation(image['id'], payload)
        update_image(image['id'], has_annotation=1)
        self._writeLabelFile(image, payload)

    # ------------------------------------------------------------------
    # Auto-Segment and shape utilities
    # ------------------------------------------------------------------
    AUTO_SEGMENT_SETTING_KEY = "annotation/auto_segment"

    def onAutoSegmentToggled(self, enabled: bool):
        """Remember whether new boxes should become segments."""
        QSettings().setValue(
            self.AUTO_SEGMENT_SETTING_KEY, "1" if enabled else "0"
        )
        self.status_bar.showMessage(
            "Auto-Segment on: new boxes become segments"
            if enabled
            else "Auto-Segment off: new boxes stay boxes",
            4000,
        )

    def _maybeAutoSegment(self, shape_data: dict):
        """Segment a freshly drawn box when Auto-Segment is enabled."""
        if not self.current_image_id or self.toolbar is None:
            return
        if not self.toolbar.isAutoSegmentEnabled():
            return
        # Only axis-aligned boxes: a polygon is already a segment and an
        # oriented box has its own shape MobileSAM would flatten.
        if (shape_data.get('shape_type') or '') != 'rectangle':
            return
        box = self._shapeBox(shape_data)
        if box is None or box[2] <= box[0] or box[3] <= box[1]:
            return

        if not mobile_sam_status().get('present'):
            reply = QMessageBox.question(
                self, "Auto-Segment",
                "Auto-Segment needs the MobileSAM model, which is not "
                "downloaded yet.\n\nDownload it now? The box stays as drawn "
                "until the model is ready.",
                QMessageBox.Yes | QMessageBox.Cancel,
            )
            if reply != QMessageBox.Yes:
                self.toolbar.setAutoSegment(False)
                self.onAutoSegmentToggled(False)
                return
            self.downloadMobileSamModel()
            return

        image = get_image(self.current_image_id)
        if not image:
            return
        image_path = self.ensure_local_image(image)
        if not image_path or not os.path.exists(image_path):
            return

        # Everything needed to find this exact shape again: the user may undo,
        # delete it, or switch images while the model runs.
        snapshot = {
            'image_id': int(self.current_image_id),
            'label': shape_data.get('label') or '',
            'points': [
                [float(point[0]), float(point[1])]
                for point in (shape_data.get('points') or [])
                if len(point) >= 2
            ],
        }

        def worker(progress_callback=None):
            service = self.mobileSamService('auto')
            polygons = service.segment_polygons(
                image_path, [box], progress_callback
            )
            return {
                'snapshot': snapshot,
                'polygon': polygons[0] if polygons else None,
                'device': service.device_description,
            }

        def on_done(result: dict):
            self._applyAutoSegmentResult(result)

        def on_error(message: str):
            self.status_bar.showMessage(
                f"Auto-Segment failed; the box was kept ({message})", 6000
            )

        self.status_bar.showMessage(
            f"Segmenting {snapshot['label'] or 'box'}…", 4000
        )
        self._runBackgroundJob(
            'auto_segment', worker, on_done, on_error, title="Auto-Segment",
        )

    @classmethod
    def _locateShape(
        cls, shapes: List[dict], snapshot: dict
    ) -> Optional[int]:
        """Find the shape a snapshot describes, newest match first."""
        label = snapshot.get('label') or ''
        wanted = snapshot.get('points') or []
        tolerance = cls.POLYGON_MATCH_TOLERANCE
        found = None
        for index, shape in enumerate(shapes or []):
            if (shape.get('label') or '') != label:
                continue
            points = shape.get('points') or []
            if len(points) != len(wanted):
                continue
            matches = True
            for point, target in zip(points, wanted):
                if (
                    abs(float(point[0]) - float(target[0])) > tolerance
                    or abs(float(point[1]) - float(target[1])) > tolerance
                ):
                    matches = False
                    break
            if matches:
                # A duplicate drawn later is the one that just triggered the
                # job, so the last match wins.
                found = index
        return found

    def _applyAutoSegmentResult(self, result: dict):
        """Replace the prompting box with the mask's polygon."""
        snapshot = result.get('snapshot') or {}
        polygon = result.get('polygon')
        image_id = snapshot.get('image_id')
        label = snapshot.get('label') or 'box'
        device = result.get('device')
        suffix = f" on {device}" if device else ""

        if not image_id or not polygon:
            self.status_bar.showMessage(
                f"Auto-Segment found no usable mask for {label}; the box "
                "was kept",
                6000,
            )
            return
        if self.canvas is None:
            return

        if image_id == self.current_image_id:
            shapes = self.canvas.getShapesData()
        else:
            annotation = get_annotation(image_id)
            shapes = list(
                ((annotation or {}).get('data') or {}).get('shapes') or []
            )

        index = self._locateShape(shapes, snapshot)
        if index is None:
            # Undone, deleted or edited while the model ran: dropping the
            # stale mask beats overwriting a shape the user has since changed.
            self.status_bar.showMessage(
                f"Auto-Segment result for {label} discarded (the box changed)",
                5000,
            )
            return

        replacement = dict(shapes[index])
        replacement['points'] = polygon
        replacement['shape_type'] = 'polygon'
        replacement['mask'] = None
        new_shapes = list(shapes)
        new_shapes[index] = replacement

        if image_id == self.current_image_id:
            # One undo step puts the box back.
            self.canvas.applyShapes(new_shapes)
        else:
            image = get_image(image_id)
            if not image:
                return
            self._saveShapesForImage(image, new_shapes)
            self._syncGridAnnotations()
        self.status_bar.showMessage(f"Segmented {label}{suffix}", 4000)

    def _refreshConvertToBBoxState(self):
        """Enable Convert to BBox whenever a project is loaded.

        The dialog offers "all images", which needs no selection, so gating the
        action on the current selection would hide a valid scope.
        """
        if self.toolbar is None:
            return
        self.toolbar.setConvertToBBoxEnabled(bool(self.current_project_id))

    def showConvertToBBox(self, checked=False):
        """Ask for a scope, then convert segments to bounding boxes."""
        if not self.current_project_id:
            QMessageBox.warning(
                self, "No Project", "Please open a project first."
            )
            return

        # Pending canvas edits must reach the dialog's counts and the writes.
        self._flushAutosave()

        annotations = get_project_annotations(self.current_project_id)
        if self.current_image_id:
            # The live canvas is the source of truth for the open image; the
            # database copy lags behind the autosave timer.
            annotations[self.current_image_id] = (
                self.canvas.getShapesData() if self.canvas else []
            )

        dialog = ConvertToBBoxDialog(
            self,
            annotations=annotations,
            labels=self._autoAnnotateLabels(),
            current_image_id=self.current_image_id,
            selected_image_ids=self.sidebar.getSelectedImageIds(),
            selected_shapes=self._selectedShapesData(),
            image_count=len(get_project_images(self.current_project_id)),
        )
        if not dialog.exec():
            return
        self._applyConvertToBBox(
            dialog.scope(), set(dialog.selectedLabels()), dialog.imageIds()
        )

    def _selectedShapesData(self) -> List[dict]:
        """Shape dicts for the current canvas selection."""
        if not self.canvas:
            return []
        shapes = self.canvas.getShapesData()
        return [
            shapes[index]
            for index in self.canvas.getSelectedIndices()
            if 0 <= index < len(shapes)
        ]

    def _applyConvertToBBox(
        self, scope: str, labels: set, image_ids: List[int]
    ):
        """Convert the chosen images' segments and persist the result."""
        if not image_ids:
            self.status_bar.showMessage("Nothing to convert", 4000)
            return

        total_converted = 0
        total_skipped = 0
        touched = 0
        current_changed = False
        others_changed = False

        for image_id in image_ids:
            if image_id == self.current_image_id and self.canvas is not None:
                source_shapes = self.canvas.getShapesData()
                # "Selected shapes" restricts the run to those positions; the
                # rest of the image is returned unchanged.
                indices = None
                if scope == CONVERT_SCOPE_SHAPES:
                    indices = set(self.canvas.getSelectedIndices())
                    if not indices:
                        continue
                new_shapes, converted, skipped = (
                    AnnotationCanvas.convertShapeDicts(
                        source_shapes, "rectangle", labels, indices
                    )
                )
                total_skipped += skipped
                if not converted:
                    continue
                # One undo step restores every shape on this image.
                self.canvas.applyShapes(new_shapes)
                current_changed = True
            else:
                image = get_image(image_id)
                if not image:
                    continue
                annotation = get_annotation(image_id)
                shapes = list(
                    ((annotation or {}).get('data') or {}).get('shapes') or []
                )
                new_shapes, converted, skipped = (
                    AnnotationCanvas.convertShapeDicts(
                        shapes, "rectangle", labels
                    )
                )
                total_skipped += skipped
                if not converted:
                    continue
                self._saveShapesForImage(image, new_shapes)
                others_changed = True

            total_converted += converted
            touched += 1

        if others_changed:
            # Other images were written straight to the database.
            self._syncGridAnnotations()

        if total_converted:
            message = (
                f"Converted {total_converted} segment(s) in {touched} image(s)"
            )
            if total_skipped:
                message += (
                    f"; skipped {total_skipped} (points, lines or locked)"
                )
            self.status_bar.showMessage(message, 6000)
        else:
            message = "Nothing to convert"
            if total_skipped:
                message += (
                    f"; {total_skipped} shape(s) cannot become boxes "
                    "(points, lines or locked)"
                )
            self.status_bar.showMessage(message, 6000)

        if current_changed:
            self._afterShapeHistoryChange()
        self._refreshConvertToBBoxState()

    # ------------------------------------------------------------------
    # YOLO
    # ------------------------------------------------------------------
    def yoloService(self, model_path: str, device: str = None) -> YOLOService:
        """Return the YOLO service for a model path + device, cached."""
        from annotation_engine.services.device import DEVICE_AUTO

        wanted = device or DEVICE_AUTO
        key = (str(model_path), wanted)
        service = self._yolo_services.get(key)
        if service is None:
            service = YOLOService(model_path, device=wanted)
            self._yolo_services[key] = service
        return service

    def loadYoloModel(self, options: dict):
        """Load a YOLO model in the background and report its task + classes."""
        model_path = options.get('model_path')
        if not model_path:
            return
        device = options.get('device') or 'auto'
        dialog = self._auto_annotate_dialog

        def worker(progress_callback=None):
            service = self.yoloService(model_path, device)
            return service.load(progress_callback)

        def on_done(info: dict):
            if dialog is not None:
                dialog.setYoloModelInfo(info.get('task'), info.get('names') or {})
                dialog.setYoloRunning(False)
            self.status_bar.showMessage(
                f"YOLO model loaded ({info.get('task')})", 3000
            )

        def on_error(message: str):
            if dialog is not None:
                dialog.setYoloRunning(False)
                dialog.yolo_task_label.setText("Failed to load model")
            QMessageBox.critical(
                self, "YOLO Load Failed", f"Could not load the model:\n{message}"
            )

        if dialog is not None:
            dialog.setYoloRunning(True)
        self._runBackgroundJob(
            'yolo_load', worker, on_done, on_error, title="Loading YOLO model",
        )

    def downloadYoloModel(self, options: dict):
        """Download a preset YOLO checkpoint into the models folder."""
        path = options.get('model_path')
        if not path:
            return
        name = os.path.basename(path)
        dialog = self._auto_annotate_dialog

        def worker(progress_callback=None):
            return str(download_yolo_model(
                name, progress_callback=progress_callback
            ))

        def on_done(saved: str):
            if dialog is not None:
                dialog._refreshYoloModels()
                dialog.setProgress(100, "YOLO checkpoint ready")
            self.status_bar.showMessage(
                f"YOLO model saved to {saved}", 5000
            )

        def on_error(message: str):
            QMessageBox.critical(
                self, "Download Failed",
                f"Could not download the YOLO model:\n{message}",
            )

        if dialog is not None:
            dialog.setYoloRunning(True)
        self._runBackgroundJob(
            'yolo_download', worker, on_done, on_error,
            title=f"Downloading {name}",
        )

    def runYolo(self, options: dict):
        """Run YOLO inference over the chosen images in the background."""
        if not self.current_project_id:
            return

        model_path = options.get('model_path')
        if not model_path:
            QMessageBox.warning(self, "YOLO", "Pick a model file first.")
            return
        labels = [name for name in (options.get('labels') or []) if name]
        if not labels:
            QMessageBox.warning(self, "YOLO", "Tick at least one label.")
            return

        conf = float(options.get('conf') or 0.25)
        iou = float(options.get('iou') or 0.45)
        device = options.get('device') or 'auto'
        scope = options.get('scope') or 'current'

        image_ids = self._resolveScopeImageIds(
            scope, options.get('image_ids')
        )
        if not image_ids:
            self._warnEmptyScope(scope, "YOLO")
            return

        # Persist in-flight edits first: shapes are appended to saved data.
        self._flushAutosave()

        tasks = []
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            project = get_project(self.current_project_id)
            if not project:
                return
            image_path = self._resolveImagePath(image, project)
            if not image_path:
                # Bytes are missing (a failed move or a deleted file): skip it
                # rather than handing a model an empty path.
                continue
            tasks.append({
                'image_id': image_id,
                'image_path': image_path,
            })

        if not tasks:
            return

        def worker(progress_callback=None):
            service = self.yoloService(model_path, device)
            results = {}
            total = len(tasks)
            for index, task in enumerate(tasks):
                def report(percent, message, _i=index):
                    overall = int(((_i + percent / 100) / total) * 100)
                    progress_callback(overall, message)
                results[task['image_id']] = service.predict(
                    task['image_path'], labels, conf, iou, report
                )
            return {'results': results, 'device': service.device_description}

        def on_done(result: dict):
            self._applyYoloResult(result)

        def on_error(message: str):
            QMessageBox.critical(
                self, "YOLO Failed", f"Inference failed:\n{message}"
            )

        self._yolo_job = self._runBackgroundJob(
            'yolo', worker, on_done, on_error, title="Running YOLO",
        )

    def _applyYoloResult(self, result: dict):
        """Add YOLO shapes; undoable on the current image, else a write."""
        self._applyGeneratedShapes(result, "YOLO")

    # ------------------------------------------------------------------
    # YOLO-E
    # ------------------------------------------------------------------
    def yoloeService(self, model_path: str, device: str = None) -> YOLOEService:
        """Return the YOLO-E service for a model path + device, cached."""
        from annotation_engine.services.device import DEVICE_AUTO

        wanted = device or DEVICE_AUTO
        key = (model_path, wanted)
        service = self._yoloe_services.get(key)
        if service is None:
            service = YOLOEService(model_path, device=wanted)
            self._yoloe_services[key] = service
        return service

    def runYoloe(self, options: dict):
        """Run YOLO-E open-vocabulary segmentation in the background."""
        if not self.current_project_id:
            return

        model_path = options.get('model_path')
        if not model_path:
            QMessageBox.warning(self, "YOLO-E", "Pick a model file first.")
            return
        mode = options.get('mode') or 'text'
        prompts = [p for p in (options.get('prompts') or []) if p]

        # Persist in-flight edits first: reference shapes are read from saved
        # annotations, so a box drawn a moment ago must be on disk already.
        self._flushAutosave()

        visual_specs = []
        if mode == 'visual':
            reference_image_ids = options.get('reference_image_ids')
            if not reference_image_ids:
                single = options.get('reference_image_id')
                reference_image_ids = [single] if single is not None else []
            references = [
                reference for reference in (
                    materialise_reference(
                        build_reference(self.current_project_id, int(image_id))
                    )
                    for image_id in reference_image_ids
                ) if reference
            ]
            visual_specs = [
                spec
                for reference in references
                for spec in visual_prompt_specs(reference)
            ]
            if not visual_specs:
                QMessageBox.warning(
                    self, "YOLO-E",
                    "The selected reference has no object boxes or polygons. "
                    "Annotate it first.",
                )
                return
        elif not prompts:
            QMessageBox.warning(self, "YOLO-E", "Enter at least one prompt.")
            return

        conf = float(options.get('conf') or 0.25)
        iou = float(options.get('iou') or 0.45)
        output = options.get('output') or 'polygon'
        device = options.get('device') or 'auto'
        scope = options.get('scope') or 'current'

        image_ids = self._resolveScopeImageIds(
            scope, options.get('image_ids')
        )
        if not image_ids:
            self._warnEmptyScope(scope, "YOLO-E")
            return

        tasks = []
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            project = get_project(self.current_project_id)
            if not project:
                return
            image_path = self._resolveImagePath(image, project)
            if not image_path:
                # Bytes are missing (a failed move or a deleted file): skip it
                # rather than handing a model an empty path.
                continue
            tasks.append({
                'image_id': image_id,
                'image_path': image_path,
            })
        if not tasks:
            return

        def worker(progress_callback=None):
            service = self.yoloeService(model_path, device)
            # Prompts and the encoder are prepared once; every image reuses
            # the cached prompt embeddings.
            if mode == 'visual':
                service.prepare_visual(
                    visual_specs,
                    lambda percent, message: progress_callback(
                        int(percent * 0.15), message
                    ),
                )
            else:
                service.prepare(
                    prompts,
                    lambda percent, message: progress_callback(
                        int(percent * 0.15), message
                    ),
                )
            results = {}
            total = len(tasks)
            for index, task in enumerate(tasks):
                def report(percent, message, _i=index):
                    overall = int(((_i + percent / 100) / total) * 100)
                    progress_callback(15 + int(overall * 0.85), message)
                results[task['image_id']] = service.predict(
                    task['image_path'], None, conf, iou, output, report
                )
            return {
                'results': results,
                'device': service.device_description,
                'output': output,
            }

        def on_done(result: dict):
            self._applyYoloeResult(result)

        def on_error(message: str):
            QMessageBox.critical(
                self._auto_annotate_dialog or self, "YOLO-E Failed",
                f"Inference failed:\n{message}"
            )

        self._yoloe_job = self._runBackgroundJob(
            'yoloe', worker, on_done, on_error, title="Running YOLO-E",
        )

    def _applyYoloeResult(self, result: dict):
        """Add YOLO-E shapes; undoable on the current image, else a write."""
        self._applyGeneratedShapes(result, "YOLO-E")

    # ------------------------------------------------------------------
    # Keypoints (localise with YOLO-E/existing shapes, then extract points)
    # ------------------------------------------------------------------
    def dinov2Service(self, device: str = None):
        """Return the shared DINOv2 keypoint service for a device."""
        from annotation_engine.services.device import DEVICE_AUTO
        from annotation_engine.services.dinov2 import DINOv2KeypointService

        wanted = device or DEVICE_AUTO
        service = self._dinov2_services.get(wanted)
        if service is None:
            service = DINOv2KeypointService(device=wanted)
            self._dinov2_services[wanted] = service
        return service

    @staticmethod
    def _pointShape(label: str, x: float, y: float, group_id) -> dict:
        return {
            'label': label or 'keypoint',
            'points': [[float(x), float(y)]],
            'group_id': group_id,
            'description': '',
            'shape_type': 'point',
            'flags': {},
            'mask': None,
        }

    def runKeypoints(self, options: dict):
        """Run the two-stage keypoint pipeline in the background."""
        if not self.current_project_id:
            return

        localizer = options.get('localizer') or 'text'
        method = options.get('method') or 'dinov2'
        model_path = options.get('model_path')
        prompts = [p for p in (options.get('prompts') or []) if p]
        reference_image_ids = options.get('reference_image_ids')
        if not reference_image_ids:
            fallback_id = options.get('reference_image_id')
            reference_image_ids = [fallback_id] if fallback_id is not None else []
        reference_image_ids = [int(i) for i in reference_image_ids]
        similarity = float(options.get('similarity_threshold') or 0.35)
        consensus = max(1, int(options.get('consensus_votes') or 1))
        margin = max(0, int(options.get('margin') or 0))
        centroid_label = (
            options.get('centroid_label') or 'centroid'
        ).strip() or 'centroid'
        device = options.get('device') or 'auto'
        scope = options.get('scope') or 'all'
        # ``None`` lets the matcher detect left/right label pairs itself; an
        # empty list turns the pairing off.
        keypoint_pairs = (
            None if options.get('pair_keypoints', True) else []
        )

        # Persist in-flight edits before reading anything: a reference that was
        # annotated a moment ago (Ctrl+S return flow) must be on disk, or the
        # worker sees the old, point-less version.
        self._flushAutosave()

        # Build one reference per selected image.  The service APIs take lists,
        # so several references become a few-shot average.
        references = [
            ref for ref in (
                materialise_reference(
                    build_reference(self.current_project_id, image_id)
                )
                for image_id in reference_image_ids
            ) if ref
        ]
        reference_objects = [
            obj
            for ref in references
            for obj in objects_with_keypoints(ref)
        ]
        visual_specs = [
            spec
            for ref in references
            for spec in visual_prompt_specs(ref)
        ]

        logger.info(
            "Keypoint run: localizer=%s method=%s references=%s scope=%s "
            "prompts=%s pairs=%s",
            localizer, method, reference_image_ids, scope, prompts,
            'auto' if keypoint_pairs is None else len(keypoint_pairs),
        )

        if localizer in ('text', 'visual'):
            if not model_path:
                QMessageBox.warning(
                    self, "Keypoints", "Pick a YOLO-E model first."
                )
                return
            if localizer == 'text' and not prompts:
                QMessageBox.warning(
                    self, "Keypoints", "Enter at least one prompt."
                )
                return
            if localizer == 'visual' and not visual_specs:
                QMessageBox.warning(
                    self, "Keypoints",
                    "The selected reference has no object boxes or polygons.",
                )
                return
        if method in ('dinov2', 'both') and not reference_objects:
            QMessageBox.information(
                self, "Keypoints",
                "DINOv2 matching needs at least one annotated reference "
                "keypoint. Annotate a reference image or use the centroid "
                "method.",
            )
            return

        # The reference images already hold their own objects and points;
        # re-running on them mostly duplicates work.  Current-image scope still
        # allows an explicit run on a reference.
        exclude_references = (
            reference_image_ids if scope in ('all', 'selected') else ()
        )
        image_ids = self._resolveScopeImageIds(
            scope,
            options.get('image_ids'),
            exclude_ids=exclude_references,
        )
        if not image_ids:
            if scope == 'selected':
                QMessageBox.information(
                    self, "Keypoints",
                    "Every selected image is already a reference. Switch "
                    "“Images” to “Current image” to re-run on one of them.",
                )
            elif scope == 'all':
                QMessageBox.information(
                    self, "Keypoints",
                    "Every project image is already a reference. Switch "
                    "“Images” to “Current image” to re-run on one of them.",
                )
            else:
                QMessageBox.warning(
                    self, "No Image",
                    "Open an image before running keypoints.",
                )
            return

        tasks = []
        project = get_project(self.current_project_id)
        if not project:
            return
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            image_path = self._resolveImagePath(image, project)
            if not image_path:
                continue
            task = {
                'image_id': image_id,
                'filename': image.get('filename') or str(image_id),
                'image_path': image_path,
            }
            if localizer == 'existing':
                annotation = get_annotation(image_id)
                shapes = (
                    list(annotation['data'].get('shapes') or [])
                    if annotation else []
                )
                task['objects'] = [
                    shape for shape in shapes if is_object_shape(shape)
                ]
                task['shapes'] = shapes
            tasks.append(task)
        if not tasks:
            return

        # "Already-drawn objects" never detects anything: it only attaches
        # keypoints to objects already annotated on each target image.  When no
        # target has one, the run is guaranteed to write nothing, so explain
        # that instead of grinding through every image and reporting "no match".
        if localizer == 'existing':
            with_objects = [task for task in tasks if task.get('objects')]
            if not with_objects:
                QMessageBox.warning(
                    self._auto_annotate_dialog or self,
                    "Keypoints",
                    "“Already-drawn objects” only adds keypoints to objects "
                    "that are already annotated on each target image. None of "
                    f"the {len(tasks)} target image(s) has an object shape, so "
                    "there is nothing to attach points to.\n\n"
                    "Switch “Localize with” to “YOLO-E visual reference” (or "
                    "“YOLO-E text prompts”) to detect objects first.",
                )
                return

        def worker(progress_callback=None):
            service = None
            prepare_end = 0
            if localizer in ('text', 'visual'):
                prepare_end = 20
                service = self.yoloeService(model_path, device)

                def prepare_progress(percent, message):
                    progress_callback(int(percent * 0.20), message)

                if localizer == 'visual':
                    service.prepare_visual(visual_specs, prepare_progress)
                else:
                    service.prepare(prompts, prepare_progress)

            dinov2 = (
                self.dinov2Service(device)
                if method in ('dinov2', 'both') else None
            )

            errors = []

            # Stage 1: locate objects on every target image.  Prompt
            # preparation already filled 0–20%, so localisation owns 20–50%.
            # Reading existing shapes is quick and shares 0–10%.
            detections = {}
            total = len(tasks)
            if localizer == 'existing':
                stage_one_start, stage_one_end = 0, 10
            else:
                stage_one_start, stage_one_end = prepare_end, 50
            stage_two_start = stage_one_end
            for index, task in enumerate(tasks):
                if localizer == 'existing':
                    detections[task['image_id']] = task['objects']
                    progress_callback(
                        stage_one_start
                        + int(
                            ((index + 1) / total)
                            * (stage_one_end - stage_one_start)
                        ),
                        f"Reading objects {index + 1}/{total}",
                    )
                    continue

                def stage_one(percent, message, _i=index):
                    overall = (_i + percent / 100) / total
                    progress_callback(
                        stage_one_start
                        + int(overall * (stage_one_end - stage_one_start)),
                        message,
                    )

                try:
                    shapes = service.predict(
                        task['image_path'], None,
                        float(options.get('conf') or 0.25),
                        float(options.get('iou') or 0.45),
                        'polygon', stage_one,
                    )
                except Exception as exc:  # one bad image must not stop the run
                    logger.exception(
                        "YOLO-E localisation failed for %s", task['image_path']
                    )
                    errors.append({
                        'image_id': task['image_id'],
                        'filename': task['filename'],
                        'stage': 'localise',
                        'message': str(exc),
                    })
                    detections[task['image_id']] = []
                    continue
                detections[task['image_id']] = self._dedupeObjectShapes([
                    shape for shape in shapes if is_object_shape(shape)
                ])

            # Stage 2: extract keypoints for each detected/existing object.
            results = {}
            empty_images = []
            objects_found = 0
            images_with_objects = 0
            images_without_objects = []
            pair_collapsed = 0
            for index, task in enumerate(tasks):
                objects = detections.get(task['image_id']) or []
                objects_found += len(objects)
                if objects:
                    images_with_objects += 1
                else:
                    images_without_objects.append(task['image_id'])
                existing_shapes = task.get('shapes') or []
                next_id = next_group_id(
                    list(existing_shapes)
                    + (objects if localizer != 'existing' else [])
                )
                new_shapes = []
                updates = []
                point_count = 0

                for object_index, object_shape in enumerate(objects):
                    try:
                        polygon = shape_polygon(object_shape)
                        bbox = shape_bbox(object_shape)
                        label = object_shape.get('label') or 'object'
                        group_id = object_shape.get('group_id')

                        if group_id is None:
                            group_id = next_id
                            next_id += 1

                        if localizer == 'existing':
                            updates.append({
                                'label': label,
                                'bbox': bbox,
                                'group_id': group_id,
                            })
                        else:
                            object_shape['group_id'] = group_id
                            new_shapes.append(object_shape)

                        if method in ('centroid', 'both') and polygon:
                            centre = polygon_centroid(polygon)
                            if centre is not None:
                                new_shapes.append(self._pointShape(
                                    centroid_label, centre[0], centre[1],
                                    group_id,
                                ))
                                point_count += 1

                        if dinov2 is not None and polygon:
                            candidates = [
                                ref for ref in reference_objects
                                if (ref.get('label') or '').lower()
                                == label.lower()
                            ]
                            if not candidates:
                                # Few-shot references may word the class
                                # differently from the detector prompt.  Only
                                # borrow across labels when the references all
                                # describe one class; mixing classes would move
                                # a wheel onto a person.
                                reference_labels = {
                                    (ref.get('label') or '').lower()
                                    for ref in reference_objects
                                }
                                if len(reference_labels) == 1:
                                    candidates = reference_objects
                            matches = dinov2.match_in_object(
                                task['image_path'], polygon, candidates,
                                similarity_threshold=similarity,
                                margin=margin,
                                progress_callback=None,
                                pairs=keypoint_pairs,
                            )
                            minimum_votes = min(consensus, len(candidates))
                            for match in matches:
                                if match.get('votes', 1) < minimum_votes:
                                    continue
                                if match.get('collapsed'):
                                    pair_collapsed += 1
                                new_shapes.append(self._pointShape(
                                    match['label'], match['x'], match['y'],
                                    group_id,
                                ))
                                point_count += 1
                    except Exception as exc:
                        # Keep whatever this object already produced (its
                        # outline and centroid) and move on to the next one.
                        logger.exception(
                            "Keypoint extraction failed for %s object %s",
                            task['image_path'], object_index,
                        )
                        errors.append({
                            'image_id': task['image_id'],
                            'filename': task['filename'],
                            'stage': 'keypoints',
                            'message': str(exc),
                        })

                if new_shapes or updates:
                    results[task['image_id']] = {
                        'shapes': new_shapes,
                        'updates': updates,
                        'points': point_count,
                        'objects': len(objects),
                    }
                else:
                    empty_images.append(task['image_id'])

                progress_callback(
                    stage_two_start
                    + int(
                        ((index + 1) / total) * (100 - stage_two_start)
                    ),
                    f"Extracting keypoints {index + 1}/{total}",
                )

            logger.info(
                "Keypoint run finished: %s image(s) with shapes, %s empty, "
                "%s error(s)",
                len(results), len(empty_images), len(errors),
            )
            return {
                'results': results,
                'empty_images': empty_images,
                'errors': errors,
                'task_count': len(tasks),
                'reference_count': len(references),
                'reference_names': [
                    ref.get('filename') for ref in references
                ],
                'localizer': localizer,
                'method': method,
                'similarity': similarity,
                'conf': float(options.get('conf') or 0.25),
                'objects_found': objects_found,
                'images_with_objects': images_with_objects,
                'images_without_objects': images_without_objects,
                'pair_collapsed': pair_collapsed,
                'device': (
                    service.device_description if service is not None
                    else (dinov2.device if dinov2 is not None else '')
                ),
            }

        def on_done(result: dict):
            self._applyKeypointResult(result)

        def on_error(message: str):
            QMessageBox.critical(
                self._auto_annotate_dialog or self, "Keypoints Failed",
                f"Keypoint transfer failed:\n{message}",
            )

        self._keypoint_job = self._runBackgroundJob(
            'dinov2_keypoint', worker, on_done, on_error,
            title="Extracting keypoints",
        )

    def _applyKeypointResult(self, result: dict):
        """Merge generated points and object-group updates into annotations.

        The results are written synchronously (not left to the autosave timer)
        and the window jumps to an image that actually received shapes, so the
        user sees the transfer immediately instead of staring at a reference
        image that was deliberately skipped.
        """
        results = result.get('results') or {}
        added_points = 0
        grouped_objects = 0
        others_changed = False
        current_changed = False
        touched_images: List[int] = []

        # Persist other images first and the open one last: saving the open
        # image refreshes labels and the grid, so it sees every other write.
        ordered = sorted(
            results.items(),
            key=lambda item: item[0] == self.current_image_id,
        )
        for image_id, payload in ordered:
            new_shapes = payload.get('shapes') or []
            updates = payload.get('updates') or []
            if not new_shapes and not updates:
                continue
            image = get_image(image_id)
            if not image:
                continue

            if image_id == self.current_image_id:
                shapes = self.canvas.getShapesData()
            else:
                annotation = get_annotation(image_id)
                shapes = (
                    list(annotation['data'].get('shapes') or [])
                    if annotation else []
                )

            for update in updates:
                index = self._findShapeIndex(shapes, update)
                if index is not None:
                    shapes[index]['group_id'] = update['group_id']
                    grouped_objects += 1

            for shape in new_shapes:
                if shape.get('shape_type') == 'point':
                    if self._hasEquivalentPoint(shapes, shape):
                        continue
                    shapes.append(shape)
                    added_points += 1
                    continue
                # Object shapes are re-detected on every run; keep one copy so
                # repeated runs do not stack identical polygons.
                if self._hasEquivalentObject(shapes, shape):
                    continue
                shapes.append(shape)
                grouped_objects += 1

            if image_id == self.current_image_id:
                self.canvas.applyShapes(shapes)
                # Persist now: relying on the 400 ms autosave timer means a
                # quick image switch can drop the freshly generated shapes.
                self.saveAnnotation(silent=True)
                current_changed = True
            else:
                self._saveShapesForImage(image, shapes)
                others_changed = True
            touched_images.append(image_id)

        if others_changed and not current_changed:
            self._syncGridAnnotations()

        produced = bool(added_points or grouped_objects)
        message = self._keypointSummary(
            result, added_points, grouped_objects
        )

        # While Auto Annotate is open it is application-modal, so any message
        # box must be parented to it or the user cannot dismiss it.
        parent = self._auto_annotate_dialog or self

        if not produced:
            # Nothing was written: keep the dialog open so the user can lower
            # the similarity or widen the scope without starting over.
            self.status_bar.showMessage(message, 15000)
            QMessageBox.information(
                parent, "Keypoints",
                message + self._keypointDiagnostics(result),
            )
            return

        # Close the modal dialog; otherwise the canvas update is invisible.
        dialog = self._auto_annotate_dialog
        if dialog is not None:
            dialog.accept()

        target = self._keypointTargetImage(touched_images)
        if target is not None and target != self.current_image_id:
            self.loadImage(target)

        # After navigation: loadImage writes its own status line.
        self.status_bar.showMessage(message, 15000)

        errors = result.get('errors') or []
        if errors:
            # The dialog is closed by now, so the main window is the parent.
            QMessageBox.warning(
                self, "Keypoints Finished With Errors",
                message + self._keypointErrorDetails(errors),
            )

    def _keypointTargetImage(self, image_ids: List[int]) -> Optional[int]:
        """Pick the image to show after a run: current one if it changed."""
        if not image_ids:
            return None
        if self.current_image_id in image_ids:
            return self.current_image_id
        return image_ids[0]

    @staticmethod
    def _keypointModeLabel(result: dict) -> str:
        """Short human-readable description of the pipeline that ran."""
        localizers = {
            'text': 'text prompts',
            'visual': 'visual reference',
            'existing': 'already-drawn objects',
        }
        methods = {
            'centroid': 'centroid',
            'dinov2': 'DINOv2',
            'both': 'centroid + DINOv2',
        }
        localizer = localizers.get(result.get('localizer') or 'text')
        method = methods.get(result.get('method') or 'dinov2')
        if localizer and method:
            return f"{localizer} · {method}"
        return localizer or method or ""

    @classmethod
    def _keypointSummary(
        cls, result: dict, added_points: int, grouped_objects: int
    ) -> str:
        device = result.get('device')
        suffix = f" on {device}" if device else ""
        mode = cls._keypointModeLabel(result)
        prefix = f"Keypoints ({mode})" if mode else "Keypoints"
        empty = result.get('empty_images') or []
        errors = result.get('errors') or []
        processed = len(result.get('results') or {})
        without_objects = result.get('images_without_objects') or []
        detail = []
        if processed:
            detail.append(f"{processed} image(s)")
        if result.get('reference_count'):
            detail.append(f"{result['reference_count']} reference(s)")
        if empty:
            detail.append(f"{len(empty)} with no match")
        elif without_objects:
            detail.append(f"{len(without_objects)} without objects")
        if errors:
            detail.append(f"{len(errors)} failed")
        summary = f" ({', '.join(detail)})" if detail else ""

        if added_points or grouped_objects:
            return (
                f"{prefix} added {added_points} point(s), linked "
                f"{grouped_objects} object(s){summary}{suffix}"
            )
        return f"{prefix} produced no new shapes{summary}{suffix}"

    @classmethod
    def _keypointDiagnostics(cls, result: dict) -> str:
        """Explain a run that wrote nothing, without guessing."""
        lines = []
        references = result.get('reference_names') or []
        if references:
            lines.append(
                "Reference(s): " + ", ".join(
                    str(name) for name in references if name
                )
            )
        if result.get('task_count'):
            lines.append(f"Images processed: {result['task_count']}")

        localizer = result.get('localizer') or 'text'
        objects_found = int(result.get('objects_found') or 0)
        empty = result.get('empty_images') or []
        errors = result.get('errors') or []

        if empty and objects_found:
            lines.append(
                "Objects were localized, but no keypoint matched in: "
                f"{len(empty)} image(s)"
            )
        elif empty:
            lines.append(f"No object localized in: {len(empty)} image(s)")
        if errors:
            lines.append(f"Errors: {len(errors)} (see the log for details)")

        collapsed = int(result.get('pair_collapsed') or 0)
        if collapsed:
            lines.append(
                f"{collapsed} left/right pair(s) put both eyes on the same "
                "spot and were saved as one point. That happens when the "
                "references mix viewpoints (frontal with profile) or the "
                "second eye is occluded; use references that all face the "
                "same way."
            )

        if objects_found:
            similarity = result.get('similarity')
            threshold = (
                f" (currently {similarity:.2f})"
                if isinstance(similarity, (int, float)) else ""
            )
            lines.append(
                "Objects were found, so localization is working. Lower "
                f"Similarity{threshold}, raise Consensus if several references "
                "are ticked, or switch the method to “Both” so centroid points "
                "are written even when DINOv2 finds nothing."
            )
        elif localizer == 'existing':
            lines.append(
                "“Already-drawn objects” does not detect anything; it only "
                "adds keypoints to objects already annotated on each target "
                "image. None of these images has one. Switch “Localize with” "
                "to “YOLO-E visual reference” or “YOLO-E text prompts” to "
                "detect objects first."
            )
        else:
            lines.append(
                "The localizer found no objects. Lower the detection "
                "confidence, make sure the reference boxes tightly frame the "
                "object, or switch Images to “Current image” to test one image "
                "first."
            )
        return "\n\n" + "\n".join(lines)

    @staticmethod
    def _keypointErrorDetails(errors: List[dict]) -> str:
        lines = []
        for error in errors[:5]:
            name = error.get('filename') or error.get('image_id')
            lines.append(f"• {name}: {error.get('message')}")
        if len(errors) > 5:
            lines.append(f"…and {len(errors) - 5} more (see the log).")
        return "\n\n" + "\n".join(lines)

    @classmethod
    def _hasEquivalentObject(cls, shapes: List[dict], candidate: dict) -> bool:
        """Whether an equivalent object outline is already annotated."""
        label = candidate.get('label')
        new_bounds = cls._polygonBounds(candidate.get('points') or [])
        if new_bounds is None:
            return False
        for shape in shapes:
            if (shape.get('shape_type') or '') == 'point':
                continue
            if (shape.get('label') or '') != label:
                continue
            bounds = cls._polygonBounds(shape.get('points') or [])
            if bounds is None:
                continue
            if all(
                abs(a - b) <= cls.POLYGON_MATCH_TOLERANCE
                for a, b in zip(bounds, new_bounds)
            ):
                return True
            # A re-run can shift a mask outline by more than the 2 px bound
            # tolerance; an almost-identical box is the same object.
            if cls._bboxIou(bounds, new_bounds) >= 0.9:
                return True
        return False

    @staticmethod
    def _bboxIou(a: List[float], b: List[float]) -> float:
        """Intersection-over-union of two ``[x1, y1, x2, y2]`` boxes."""
        width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        intersection = width * height
        if intersection <= 0:
            return 0.0
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return intersection / union if union else 0.0

    @classmethod
    def _dedupeObjectShapes(
        cls, shapes: List[dict], iou_threshold: float = 0.8
    ) -> List[dict]:
        """Drop near-identical detections of the same label.

        YOLO-E occasionally emits two masks for one object (slightly different
        outlines).  NMS works on boxes, so overlapping masks can slip through;
        anything above ``iou_threshold`` on the same label is one object.
        """
        kept: List[dict] = []
        kept_bounds: List[Optional[List[float]]] = []
        for shape in shapes:
            bounds = shape_bbox(shape)
            duplicate = False
            for other, other_bounds in zip(kept, kept_bounds):
                if (other.get('label') or '') != (shape.get('label') or ''):
                    continue
                if bounds is None or other_bounds is None:
                    continue
                if cls._bboxIou(bounds, other_bounds) >= iou_threshold:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(shape)
                kept_bounds.append(bounds)
        return kept

    @classmethod
    def _findShapeIndex(cls, shapes: List[dict], update: dict):
        """Locate an existing object by label + bounds."""
        bbox = update.get('bbox')
        label = update.get('label')
        if not bbox:
            return None
        for index, shape in enumerate(shapes):
            if (shape.get('shape_type') or '') == 'point':
                continue
            if (shape.get('label') or '') != label:
                continue
            bounds = cls._polygonBounds(shape.get('points') or [])
            if bounds is None:
                continue
            if all(
                abs(a - b) <= cls.POLYGON_MATCH_TOLERANCE
                for a, b in zip(bounds, bbox)
            ):
                return index
        return None

    @classmethod
    def _hasEquivalentPoint(cls, shapes: List[dict], point: dict) -> bool:
        """Whether a point with this label already exists nearby."""
        points = point.get('points') or []
        if not points:
            return False
        x, y = float(points[0][0]), float(points[0][1])
        label = point.get('label')
        for shape in shapes:
            if (shape.get('shape_type') or '') != 'point':
                continue
            if (shape.get('label') or '') != label:
                continue
            existing = shape.get('points') or []
            if not existing:
                continue
            ex, ey = float(existing[0][0]), float(existing[0][1])
            if abs(ex - x) <= 2.0 and abs(ey - y) <= 2.0:
                return True
        return False

    def _applyGeneratedShapes(self, result: dict, engine: str) -> int:
        """Shared shape write-back for the auto-annotation services.

        Shapes for the open image go through the canvas so they are undoable;
        other images are written straight to the database and label file.
        """
        results = result.get('results') or {}
        added = 0
        others_changed = False
        current_changed = False

        # Open image last: saving it refreshes labels and the grid, so it must
        # see every other image's write first.
        ordered = sorted(
            results.items(),
            key=lambda item: item[0] == self.current_image_id,
        )
        for image_id, shapes in ordered:
            if not shapes:
                continue
            image = get_image(image_id)
            if not image:
                continue

            if image_id == self.current_image_id:
                self.canvas.appendShapes(shapes)
                self.saveAnnotation(silent=True)
                current_changed = True
            else:
                annotation = get_annotation(image_id)
                existing = annotation['data'].get('shapes', []) if annotation else []
                self._saveShapesForImage(image, list(existing) + list(shapes))
                others_changed = True
            added += len(shapes)

        if others_changed and not current_changed:
            self._syncGridAnnotations()

        device = result.get('device')
        suffix = f" on {device}" if device else ""
        if added:
            self.status_bar.showMessage(
                f"{engine} added {added} shape(s){suffix}", 6000
            )
        else:
            self.status_bar.showMessage(
                f"{engine} produced no detections", 5000
            )
        return added

    def downloadYoloeModel(self, options: dict):
        """Download a preset YOLO-E checkpoint into the models folder."""
        path = options.get('model_path')
        if not path:
            return
        name = os.path.basename(path)
        dialog = self._auto_annotate_dialog

        def worker(progress_callback=None):
            return str(download_yolo_model(
                name, progress_callback=progress_callback
            ))

        def on_done(saved: str):
            if dialog is not None:
                dialog._refreshYoloeModels()
                dialog.setProgress(100, "YOLO-E checkpoint ready")
            self.status_bar.showMessage(
                f"YOLO-E model saved to {saved}", 5000
            )

        def on_error(message: str):
            QMessageBox.critical(
                self, "Download Failed",
                f"Could not download the YOLO-E model:\n{message}",
            )

        if dialog is not None:
            dialog.setYoloeRunning(True)
        self._runBackgroundJob(
            'yoloe_download', worker, on_done, on_error,
            title=f"Downloading {name}",
        )

    def downloadYoloeTextEncoder(self, options: dict):
        """Download the MobileCLIP text encoder YOLO-E needs for prompts."""
        variant = options.get('variant') or 'mobileclip2:b'
        dialog = self._auto_annotate_dialog

        def worker(progress_callback=None):
            return str(ensure_yoloe_text_encoder(
                variant, progress_callback=progress_callback
            ))

        def on_done(saved: str):
            if dialog is not None:
                dialog.refreshYoloeStatus()
                dialog.setProgress(100, "YOLO-E text encoder ready")
            self.status_bar.showMessage(
                f"YOLO-E text encoder saved to {saved}", 5000
            )

        def on_error(message: str):
            QMessageBox.critical(
                self, "Download Failed",
                f"Could not download the YOLO-E text encoder:\n{message}",
            )

        if dialog is not None:
            dialog.setYoloeRunning(True)
        self._runBackgroundJob(
            'yoloe_encoder_download', worker, on_done, on_error,
            title="Downloading YOLO-E text encoder",
        )

    # ------------------------------------------------------------------
    # Grounding DINO
    # ------------------------------------------------------------------
    def _hfApiKey(self) -> str:
        encrypted = get_setting('hf_api_key_encrypted', '') or ''
        return self.encryption.decrypt(encrypted) if encrypted else ''

    def groundingDinoMode(self) -> str:
        if self._grounding_dino_mode is None:
            self._grounding_dino_mode = grounding_dino_mode()
        return self._grounding_dino_mode

    def localGroundingDinoService(self, device: str = None):
        from annotation_engine.services.device import DEVICE_AUTO

        key = device or DEVICE_AUTO
        service = self._local_grounding_dino.get(key)
        if service is None:
            service = LocalGroundingDINOService(device=key)
            self._local_grounding_dino[key] = service
        return service

    def runGroundingDINO(self, options: dict):
        """Run Grounding DINO (local GPU or HF cloud) in the background."""
        if not self.current_project_id:
            return
        prompts = [p for p in (options.get('prompts') or []) if p]
        if not prompts:
            return
        threshold = float(options.get('threshold') or 0.3)
        device = options.get('device') or 'auto'
        scope = options.get('scope') or 'current'
        mode = options.get('mode') or self.groundingDinoMode()

        api_key = ''
        if mode == 'cloud':
            api_key = self._hfApiKey()
            if not api_key:
                QMessageBox.warning(
                    self, "Grounding DINO",
                    "Cloud mode requires a Hugging Face API key.\n"
                    "Set it in Settings → API Keys.",
                )
                return
            scope = 'current'  # cloud processes one image at a time

        image_ids = self._resolveScopeImageIds(
            scope, options.get('image_ids')
        )
        if not image_ids:
            self._warnEmptyScope(scope, "Grounding DINO")
            return

        self._flushAutosave()

        tasks = []
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            project = get_project(self.current_project_id)
            if not project:
                return
            image_path = self._resolveImagePath(image, project)
            if not image_path:
                # Bytes are missing (a failed move or a deleted file): skip it
                # rather than handing a model an empty path.
                continue
            tasks.append({
                'image_id': image_id,
                'image_path': image_path,
            })
        if not tasks:
            return

        text_prompt = ', '.join(prompts)

        def worker(progress_callback=None):
            if mode == 'local':
                service = self.localGroundingDinoService(device)
                device_label = service.device_description
            else:
                service = GroundingDINOSync(api_key)
                device_label = 'cloud'
            results = {}
            total = len(tasks)
            for i, task in enumerate(tasks):
                def report(percent, message, _i=i):
                    overall = int(((_i + percent / 100) / total) * 100)
                    progress_callback(overall, message)
                try:
                    if mode == 'local':
                        dets = service.detect(task['image_path'], prompts, threshold, report)
                    else:
                        dets = service.detect(task['image_path'], text_prompt, threshold, report)
                    results[task['image_id']] = dets
                except Exception as exc:
                    logger.warning(
                        "Grounding DINO failed on image %s: %s", task['image_id'], exc
                    )
                    results[task['image_id']] = []
            return {'results': results, 'mode': mode, 'device': device_label}

        def on_done(result: dict):
            self._applyGroundingDinoResult(result)

        def on_error(message: str):
            QMessageBox.critical(
                self, "Grounding DINO Failed", f"Inference failed:\n{message}"
            )

        self._grounding_dino_job = self._runBackgroundJob(
            'grounding_dino', worker, on_done, on_error,
            title="Running Grounding DINO",
        )

    def _applyGroundingDinoResult(self, result: dict):
        """Add detected rectangles; undoable current, direct write for others."""
        results = result.get('results') or {}
        added = 0
        others_changed = False
        current_changed = False
        ordered = sorted(
            results.items(),
            key=lambda item: item[0] == self.current_image_id,
        )
        for image_id, detections in ordered:
            if not detections:
                continue
            image = get_image(image_id)
            if not image:
                continue

            shapes = []
            for det in detections:
                box = det.get('box') or []
                if len(box) < 4:
                    continue
                x1, y1, x2, y2 = box[:4]
                shapes.append({
                    'label': det.get('label') or 'object',
                    'points': [[x1, y1], [x2, y2]],
                    'group_id': None,
                    'description': '',
                    'shape_type': 'rectangle',
                    'flags': {},
                    'mask': None,
                })
            if not shapes:
                continue

            if image_id == self.current_image_id:
                self.canvas.appendShapes(shapes)
                self.saveAnnotation(silent=True)
                current_changed = True
            else:
                annotation = get_annotation(image_id)
                existing = annotation['data'].get('shapes', []) if annotation else []
                self._saveShapesForImage(image, list(existing) + shapes)
                others_changed = True
            added += len(shapes)

        if others_changed and not current_changed:
            self._syncGridAnnotations()

        mode = result.get('mode')
        if added:
            self.status_bar.showMessage(
                f"Grounding DINO added {added} shape(s) ({mode})", 6000
            )
        else:
            self.status_bar.showMessage("Grounding DINO found no objects", 5000)

    # ------------------------------------------------------------------
    # Prompt OBB (Grounding DINO -> MobileSAM -> min-area rotated box)
    # ------------------------------------------------------------------
    def runPromptObb(self, options: dict):
        """Run the Grounding DINO → MobileSAM → oriented-box pipeline.

        DINO supplies an axis-aligned box per prompted object, MobileSAM turns
        each box into a mask, and ``cv2.minAreaRect`` fits the mask's tight
        rotated rectangle.  The mask is what supplies the geometry; neither
        model knows which way the object faces.
        """
        if not self.current_project_id:
            return
        prompts = [p for p in (options.get('prompts') or []) if p]
        if not prompts:
            return

        threshold = float(options.get('threshold') or 0.3)
        min_mask_score = float(options.get('min_mask_score') or 0.0)
        fallback_box = bool(options.get('fallback_box', True))
        device = options.get('device') or 'auto'
        scope = options.get('scope') or 'current'
        mode = options.get('mode') or self.groundingDinoMode()

        api_key = ''
        if mode == 'cloud':
            api_key = self._hfApiKey()
            if not api_key:
                QMessageBox.warning(
                    self, "Prompt OBB",
                    "Cloud mode requires a Hugging Face API key.\n"
                    "Set it in Settings → API Keys.",
                )
                return
            scope = 'current'  # cloud processes one image at a time

        image_ids = self._resolveScopeImageIds(
            scope, options.get('image_ids')
        )
        if not image_ids:
            self._warnEmptyScope(scope, "Prompt OBB")
            return

        self._flushAutosave()

        tasks = []
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            project = get_project(self.current_project_id)
            if not project:
                return
            image_path = self._resolveImagePath(image, project)
            if not image_path:
                # Bytes are missing (a failed move or a deleted file): skip it
                # rather than handing a model an empty path.
                continue
            tasks.append({
                'image_id': image_id,
                'image_path': image_path,
            })
        if not tasks:
            return

        text_prompt = ', '.join(prompts)

        def worker(progress_callback=None):
            if mode == 'local':
                detector = self.localGroundingDinoService(device)
                device_label = detector.device_description
            else:
                detector = GroundingDINOSync(api_key)
                device_label = 'cloud'
            segmenter = self.mobileSamService(device)
            results = {}
            fallback_count = 0
            dropped_count = 0
            total = len(tasks)

            for index, task in enumerate(tasks):
                def report(percent, message, _i=index):
                    overall = int(((_i + percent / 100) / total) * 100)
                    progress_callback(overall, message)

                # DINO owns the first 45% of an image and MobileSAM the rest:
                # a mask cannot exist before its box does.
                def detect_report(percent, message, _report=report):
                    _report(int(percent * 0.45), message)

                def segment_report(percent, message, _report=report):
                    _report(45 + int(percent * 0.55), message)

                shapes = []
                try:
                    if mode == 'local':
                        detections = detector.detect(
                            task['image_path'], prompts, threshold,
                            detect_report,
                        )
                    else:
                        detections = detector.detect(
                            task['image_path'], text_prompt, threshold,
                            detect_report,
                        )
                    usable = [
                        (det.get('box') or [], det.get('label') or 'object')
                        for det in detections
                        if len(det.get('box') or []) >= 4
                    ]
                    if usable:
                        entries = segmenter.segment_oriented(
                            task['image_path'],
                            [box[:4] for box, _ in usable],
                            [label for _, label in usable],
                            segment_report,
                            min_score=min_mask_score,
                        )
                        used = set()
                        for prompt_index, label, corners in entries:
                            used.add(prompt_index)
                            shapes.append(oriented_shape(label, corners))
                        missing = len(usable) - len(used)
                        if missing:
                            if fallback_box:
                                for prompt_index, (box, label) in enumerate(usable):
                                    if prompt_index in used:
                                        continue
                                    shapes.append(
                                        fallback_rectangle_shape(label, box)
                                    )
                                fallback_count += missing
                            else:
                                dropped_count += missing
                except Exception as exc:
                    # One unreadable image must not abort a multi-image run.
                    logger.warning(
                        "Prompt OBB failed on image %s: %s",
                        task['image_id'], exc,
                    )
                    shapes = []

                results[task['image_id']] = shapes

            return {
                'results': results,
                'mode': mode,
                'device': device_label,
                'fallback_count': fallback_count,
                'dropped_count': dropped_count,
            }

        def on_done(result: dict):
            added = self._applyGeneratedShapes(result, "Prompt OBB")
            notes = []
            fallbacks = result.get('fallback_count') or 0
            dropped = result.get('dropped_count') or 0
            if fallbacks:
                notes.append(f"{fallbacks} box(es) kept axis-aligned")
            if dropped:
                notes.append(f"{dropped} box(es) dropped (no mask)")
            if added and notes:
                self.status_bar.showMessage(
                    f"Prompt OBB added {added} shape(s); " + ", ".join(notes),
                    6000,
                )

        def on_error(message: str):
            QMessageBox.critical(
                self, "Prompt OBB Failed", f"Inference failed:\n{message}"
            )

        self._prompt_obb_job = self._runBackgroundJob(
            'prompt_obb', worker, on_done, on_error,
            title="Running Prompt OBB",
        )

    def _runBackgroundJob(self, job_type: str, worker, on_done, on_error,
                          *, title: str) -> str:
        """Run ``worker`` off the UI thread and report its outcome.

        The job queue injects a ``progress_callback`` keyword argument, so
        workers must accept one. Signals are queued to the main thread, so
        connecting after ``enqueue`` cannot miss the result.
        """
        holder: dict = {}

        def run(progress_callback=None):
            try:
                holder['result'] = worker(progress_callback=progress_callback)
                return {'ok': True}
            except Exception as exc:  # reported through the job's error signal
                holder['error'] = str(exc)
                raise

        if job_type == 'mobile_sam' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setMobileSamRunning(True)
        if job_type == 'yolo' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setYoloRunning(True)
        if job_type == 'yolo_download' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setYoloRunning(True)
        if job_type == 'yoloe' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setYoloeRunning(True)
        if job_type == 'grounding_dino' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setGroundingDinoRunning(True)
        if job_type == 'prompt_obb' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setPromptObbRunning(True)
        if job_type == 'dinov2_keypoint' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setKeypointsRunning(True)
        if job_type == 'sync':
            self._sync_progress = ProgressDialog(
                title, "Uploading annotations and snapshot…", self
            )
            self._sync_progress.setBusy("Connecting to the server…")
            self._sync_progress.show()
            if self.toolbar is not None:
                self.toolbar.sync_action.setEnabled(False)

        job_id = self.job_queue.enqueue(job_type, run)
        holder['job_id'] = job_id
        holder['job_type'] = job_type

        if job_type == 'sync' and self._sync_progress is not None:
            self._sync_progress.cancelled.connect(
                lambda: self.job_queue.cancel_job(job_id)
            )

        def finished(finished_id: str, _result: dict):
            if finished_id != job_id:
                return
            self._detachJobHandlers(finished, failed)
            on_done(holder.get('result'))
            # Drop the entry only after the callback ran: the holder is what
            # keeps these closures alive for the signal connection.
            self._managed_jobs.pop(job_id, None)
            self._finishManagedJob(job_type)

        def failed(failed_id: str, message: str):
            if failed_id != job_id:
                return
            self._detachJobHandlers(finished, failed)
            on_error(holder.get('error') or message)
            self._managed_jobs.pop(job_id, None)
            self._finishManagedJob(job_type)

        holder['handlers'] = (finished, failed)
        self._managed_jobs[job_id] = holder
        self.job_queue.jobFinished.connect(finished)
        self.job_queue.jobFailed.connect(failed)
        return job_id

    def _detachJobHandlers(self, finished, failed):
        """Disconnect a job's one-shot result handlers."""
        try:
            self.job_queue.jobFinished.disconnect(finished)
        except (RuntimeError, TypeError):
            pass
        try:
            self.job_queue.jobFailed.disconnect(failed)
        except (RuntimeError, TypeError):
            pass

    def _finishManagedJob(self, job_type: str):
        """Clear per-job UI state once a self-managed job settles."""
        if job_type == 'mobile_sam':
            self._mobile_sam_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setMobileSamRunning(False)
        elif job_type == 'yolo':
            self._yolo_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setYoloRunning(False)
        elif job_type == 'yolo_download':
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.refreshYoloStatus()
                self._auto_annotate_dialog.setYoloRunning(False)
        elif job_type == 'yoloe':
            self._yoloe_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setYoloeRunning(False)
        elif job_type in ('yoloe_download', 'yoloe_encoder_download'):
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.refreshYoloeStatus()
                self._auto_annotate_dialog.setYoloeRunning(False)
        elif job_type == 'grounding_dino':
            self._grounding_dino_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setGroundingDinoRunning(False)
        elif job_type == 'prompt_obb':
            self._prompt_obb_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setPromptObbRunning(False)
        elif job_type == 'dinov2_keypoint':
            self._keypoint_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setKeypointsRunning(False)
        elif job_type == 'sync':
            self._sync_job = None
            self._closeSyncProgress()
            if self.toolbar is not None:
                self.toolbar.sync_action.setEnabled(True)
        elif job_type == 'backup_toggle':
            self._backup_job = None
            self._closeBackupProgress()
    
    def onJobStarted(self, job_id: str):
        if job_id in self._managed_jobs:
            # Managed jobs drive their own dialog instead of the modal
            # progress window.
            if self._managed_jobs[job_id].get('job_type') == 'sync':
                if self._sync_progress is not None:
                    self._sync_progress.setBusy("Connecting to the server…")
                return
            if self._managed_jobs[job_id].get('job_type') == 'backup_toggle':
                if self._backup_progress is not None:
                    self._backup_progress.setBusy("Preparing…")
                return
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setProgress(0, "Starting...")
            if getattr(self, "_export_dialog", None) is not None:
                self._export_dialog.setServerProgress(0, "Starting…")
            return
        self.showProgressDialog(f"Job {job_id}", "Starting...")
    
    def onJobProgress(self, job_id: str, progress: int, message: str):
        if job_id in self._managed_jobs:
            if self._managed_jobs[job_id].get('job_type') == 'sync':
                if self._sync_progress is not None:
                    self._sync_progress.setProgress(progress, message)
                return
            if self._managed_jobs[job_id].get('job_type') == 'backup_toggle':
                if self._backup_progress is not None:
                    self._backup_progress.setProgress(progress, message)
                return
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setProgress(progress, message)
            if getattr(self, "_export_dialog", None) is not None:
                self._export_dialog.setServerProgress(progress, message)
            return
        if self.progress_dialog:
            self.progress_dialog.setProgress(progress, message)
    
    def onJobFinished(self, job_id: str, result: dict):
        if job_id in self._managed_jobs:
            # Self-managed jobs report through their own callbacks, which also
            # own the cleanup of this entry.
            return
        self.hideProgressDialog()
        self.handleAutoAnnotateResult(job_id, result)
        QMessageBox.information(self, "Complete", f"Job {job_id} completed.")
    
    def onJobFailed(self, job_id: str, error: str):
        if job_id in self._managed_jobs:
            return
        self.hideProgressDialog()
        QMessageBox.critical(self, "Job Failed", f"Job {job_id} failed:\n{error}")
    
    def showProgressDialog(self, title: str, message: str):
        self.progress_dialog = ProgressDialog(title, message, self)
        self.progress_dialog.show()
    
    def hideProgressDialog(self):
        if self.progress_dialog:
            self.progress_dialog.close()
            self.progress_dialog = None
    
    def handleAutoAnnotateResult(self, job_id: str, result: dict):
        if 'annotations' in result and self.current_image_id:
            self.canvas.loadShapes(result['annotations'])
            self.syncLabelsFromShapes()
            self._markDirty()
    
    # Export
    def exportDataset(self):
        if not self.current_project_id:
            QMessageBox.warning(self, "No Project", "Please open a project first.")
            return
        
        dialog = ExportDialog(
            self, self.current_project_id, image_resolver=self.ensure_local_image
        )
        dialog.exportToServerRequested.connect(
            lambda options, d=dialog: self._exportToServer(options, d)
        )
        self._export_dialog = dialog
        try:
            dialog.exec()
        finally:
            self._export_dialog = None
    
    def _exportImageResolver(self, project_id: int):
        """Return a thread-safe image resolver for background exports.

        Runs on a worker thread, so it must not touch the prefetcher (which
        owns a QThread) or the main-thread SSH client. It keeps one dedicated
        connection and caches files into the project's local cache dir.
        """
        project = get_project(project_id)
        if not project or not project.get('remote_host'):
            return self.ensure_local_image

        holder = {'client': None}

        def resolve(image: dict):
            local_path = os.path.join(project['base_path'], image['relative_path'])
            if os.path.exists(local_path):
                return local_path
            try:
                if holder['client'] is None:
                    holder['client'] = self._newSshClient(project_id)
                client = holder['client']
                if client is None:
                    return None
                remote_path = self._remotePathFor(image, project)
                if client.fetch(remote_path, local_path):
                    self._backfillFromFile(image, local_path)
                    return local_path
            except Exception as exc:
                logger.warning("Export fetch failed for %s: %s", image['id'], exc)
                holder['client'] = None
            return None

        resolve.close = lambda: (
            holder['client'].close() if holder['client'] is not None else None
        )
        return resolve

    def _exportToServer(self, options: dict, dialog: ExportDialog):
        """Export into a local staging folder, then upload it to the server."""
        if not self.current_project_id:
            return
        project = get_project(self.current_project_id)
        if not project or not project.get('remote_host'):
            dialog.finishServerExport(False, "This project is not an SSH project.")
            return

        remote_path = (options.get('remote_path') or '').rstrip('/')
        if not remote_path:
            dialog.finishServerExport(False, "Enter a remote path.")
            return
        project_id = self.current_project_id

        def worker(progress_callback=None):
            staging = Path(tempfile.mkdtemp(prefix='ae_export_'))
            resolver = self._exportImageResolver(project_id)
            try:
                service = ExportService(project_id, image_resolver=resolver)
                total_steps = 2
                step = 0

                def report(percent, message):
                    if progress_callback:
                        overall = int(((step + percent / 100) / total_steps) * 100)
                        progress_callback(overall, message)

                if options.get('want_yolo'):
                    ok = service.export_yolo(
                        staging / 'yolo',
                        use_split=options.get('use_split', True),
                        split_distribution=options.get('split_distribution'),
                        include_bboxes=options.get('include_bboxes', True),
                        include_obb=options.get('include_obb', True),
                        include_polygons=options.get('include_polygons', False),
                        include_keypoints=options.get('include_keypoints', False),
                        progress_callback=report,
                        output_root_override=remote_path,
                    )
                    if not ok:
                        raise RuntimeError("YOLO export failed")
                step = 1
                if options.get('want_labelme'):
                    ok = service.export_labelme(
                        staging / 'labelme',
                        copy_images=True,
                        progress_callback=report,
                    )
                    if not ok:
                        raise RuntimeError("LabelMe export failed")
                step = 2

                uploaded = 0
                client = self._newSshClient(project_id)
                if client is None:
                    raise RuntimeError("Could not connect to the server")
                try:
                    uploaded = client.upload_tree(
                        staging, remote_path, progress_callback
                    )
                finally:
                    client.close()
                return {
                    'uploaded': uploaded,
                    'skipped': service.skipped_images,
                    'remote_path': remote_path,
                }
            finally:
                close = getattr(resolver, 'close', None)
                if close is not None:
                    close()
                import shutil as _shutil

                _shutil.rmtree(staging, ignore_errors=True)

        def on_done(result: dict):
            message = f"Uploaded {result['uploaded']} file(s) to:\n{result['remote_path']}"
            if result.get('skipped'):
                message += f"\n\n{result['skipped']} image(s) could not be fetched and were skipped."
            dialog.finishServerExport(True, message, result['remote_path'])
            self.status_bar.showMessage(
                f"Export uploaded to {result['remote_path']}", 5000
            )

        def on_error(message: str):
            dialog.finishServerExport(False, f"Export failed:\n{message}")

        self._runBackgroundJob(
            'export', worker, on_done, on_error, title="Exporting to server",
        )
    
    # Settings
    def showSettings(self):
        dialog = SettingsDialog(self)
        if dialog.exec():
            self.applySettings()
    
    def applySettings(self):
        """Re-apply the theme and the autosave interval after a settings change.

        The theme is applied at application scope by ThemeManager, which is
        what makes the change reach parentless dialogs, tooltips and menus as
        well as this window.
        """
        ThemeManager.instance().apply()
        self._applyAutosaveInterval()

    def _onThemeChanged(self, name: str):
        """Refresh the parts that paint themselves instead of using QSS.

        Toolbar/sidebar icons are recoloured pixmaps and the image grid draws
        its own tiles, so neither follows a stylesheet change on its own.
        """
        for widget, method in (
            (self.toolbar, "refreshIcons"),
            (self.zoom_widget, "refreshIcons"),
            (self.sidebar, "refreshTheme"),
            (self.label_list, "refreshIcons"),
        ):
            refresh = getattr(widget, method, None)
            if callable(refresh):
                refresh()
    
    # View toggles
    def toggleSidebar(self, visible: bool):
        for dock in self.findChildren(QDockWidget):
            if dock.widget() == self.sidebar:
                dock.setVisible(visible)
                break
    
    def toggleLabelsPanel(self, visible: bool):
        for dock in self.findChildren(QDockWidget):
            if dock.widget() == self.label_list:
                dock.setVisible(visible)
                break
    
    # About
    def showAbout(self):
        QMessageBox.about(self, f"About {APP_NAME}",
            f"<h3>{APP_NAME} v{APP_VERSION}</h3>"
            "<p>Hybrid Image Annotation Application</p>"
            "<p>Powered by LabelMe, Grounding DINO, MobileSAM, and DINOv2</p>"
            "<p>Licensed under GPL-3.0</p>"
        )
    
    # Settings persistence
    def loadRecentProjectsMenu(self):
        """Populate the recent projects menu, most recently used first."""
        self.recent_menu.clear()
        # Same ordering as the welcome screen: every project is reachable,
        # not only the ones in the capped recent list.
        projects = get_projects_by_recency()
        for project in projects:
            pid = project['id']
            action = QAction(f"{project['name']} ({project['base_path']})", self)
            action.setData(pid)
            action.triggered.connect(lambda checked, p=pid: self.loadProject(p))
            self.recent_menu.addAction(action)
        
        if not projects:
            action = QAction("No recent projects", self)
            action.setEnabled(False)
            self.recent_menu.addAction(action)
    
    # Settings persistence
    def restoreSettings(self):
        settings = QSettings()
        
        geometry = settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        
        state = settings.value("windowState")
        if state:
            self.restoreState(state)

        self._applyAutosaveInterval()

        if self.toolbar is not None:
            self.toolbar.setAutoSegment(
                str(settings.value(self.AUTO_SEGMENT_SETTING_KEY, "0"))
                .strip().lower() in ("1", "true", "yes", "on")
            )
    
    def saveSettings(self):
        settings = QSettings()
        settings.setValue("geometry", self.saveGeometry())
        settings.setValue("windowState", self.saveState())
        
        if self.main_splitter:
            settings.setValue("sidebar_width", self.main_splitter.sizes()[0])
    
    def closeEvent(self, event):
        self._flushAutosave()
        if self.current_project_id and self.annotations_dirty:
            reply = QMessageBox.question(
                self, "Unsaved Changes",
                "There are unsaved annotations. Save before closing?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
            )
            if reply == QMessageBox.Save:
                self.saveAnnotation()
            elif reply == QMessageBox.Cancel:
                event.ignore()
                return
        
        self._stopPrewarm()
        # Let running jobs finish before their SSH clients / canvases go away.
        self.job_queue.shutdown()
        self._closeAllSshClients()
        self._stopPrefetcher()
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self.saveSettings()
        super().closeEvent(event)
    
    def _stopPrewarm(self):
        """Wait for the warm-up thread so it is never destroyed mid-run."""
        thread = self._prewarm_thread
        if thread is None:
            return
        thread.quit()
        thread.wait(5000)
        self._prewarm_thread = None
        self._prewarm_worker = None