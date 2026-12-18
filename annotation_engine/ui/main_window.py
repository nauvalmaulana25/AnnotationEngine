"""
AnnotationEngine Desktop - Main Window (Simplified Working Version)
"""
import logging
from pathlib import Path
from typing import Optional, List
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QSplitter, QDockWidget, QToolBar,
    QMessageBox, QVBoxLayout, QHBoxLayout, QLabel, QScrollArea, QFrame,
    QPushButton, QSizePolicy, QAbstractButton,
)
from PySide6.QtCore import Qt, QSettings, Signal, QThread, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence
from annotation_engine.config import APP_NAME, APP_VERSION, TOOL_NAMES
from annotation_engine.core.database import get_projects_by_recency
from annotation_engine.ui.theme import ThemeManager
from annotation_engine.ui.widgets.image_grid import ImageGridWidget
from annotation_engine.ui.widgets.sidebar import SidebarWidget
from annotation_engine.ui.widgets.toolbar import AnnotationToolbar
from annotation_engine.ui.widgets.status_bar import AnnotationStatusBar
from annotation_engine.ui.widgets.zoom_widget import ZoomWidget
from annotation_engine.ui.widgets.label_list import LabelListWidget
from annotation_engine.ui.dialogs.settings_dialog import SettingsDialog
from annotation_engine.ui.dialogs.auto_annotate import AutoAnnotateDialog
from annotation_engine.ui.dialogs.progress_dialog import ProgressDialog
from annotation_engine.ui.main_window_mixins import (
    ProjectMixin, NavigationMixin, LabelsMixin, PersistenceMixin, SshMixin,
    SyncMixin, JobsMixin, AutoAnnotateMixin, ExportMixin, ImageActionsMixin,
)
from annotation_engine.ui.canvas import AnnotationCanvas
from annotation_engine.ui.input_monitor import install_input_monitor
from annotation_engine.utils.encryption import EncryptionManager
from annotation_engine.services.job_queue import JobQueue
from annotation_engine.services.mobile_sam import MobileSAMService
from annotation_engine.services.thumbnail_prefetcher import (
    ThumbnailPrefetcher, ThumbnailLoader,
)

# Project root for resources
PROJECT_ROOT = Path(__file__).parent.parent.parent

logger = logging.getLogger(__name__)


class MainWindow(
    ProjectMixin, NavigationMixin, LabelsMixin, PersistenceMixin, SshMixin,
    SyncMixin, JobsMixin, AutoAnnotateMixin, ExportMixin, ImageActionsMixin,
    QMainWindow,
):
    """Main application window."""
    
    # Signals
    projectLoaded = Signal(int)  # project_id
    imageSelected = Signal(int)  # image_id
    toolChanged = Signal(str)    # tool_name
    
    def __init__(self):
        super().__init__()
        self._input_monitor = install_input_monitor()
        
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
        self._prompt_obb_job: Optional[str] = None
        self._ssh_clients: dict = {}
        self._prefetcher: Optional[ThumbnailPrefetcher] = None
        self._prefetch_project_id: Optional[int] = None
        self._thumb_loader: Optional[ThumbnailLoader] = None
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
        self._dock_panel_names: dict = {}
        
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
        self.sidebar_dock: Optional[QDockWidget] = None
        self.label_dock: Optional[QDockWidget] = None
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
        """Build the window: toolbar, banner, docks, canvas, zoom, status, menus."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self._buildToolbar()
        self._buildEmptyProjectBanner(main_layout)

        # Main splitter (sidebar | canvas).  The stretch factor is what keeps
        # the banner at its size hint instead of sharing the surplus with it.
        self.main_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(self.main_splitter, 1)

        self._buildImageDock()
        self._buildLabelsDock()
        self._buildCanvasArea()
        self._buildZoomToolbar()
        self._buildStatusBar()

        self.setupMenuBar()
        self._installWindowIcon()

    def _buildToolbar(self):
        """Add the main annotation toolbar."""
        # Toolbar
        self.toolbar = AnnotationToolbar(self)
        self.toolbar.setObjectName("main_toolbar")
        self.addToolBar(Qt.TopToolBarArea, self.toolbar)

    def _buildEmptyProjectBanner(self, main_layout):
        """Add the non-blocking pointer to Auto Annotate."""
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

    def _buildImageDock(self):
        """Add the image-grid dock on the left."""
        # Left sidebar
        self.sidebar = SidebarWidget(self)
        self.sidebar_dock = QDockWidget("Images", self)
        self.sidebar_dock.setObjectName("images_dock")
        self.sidebar_dock.setWidget(self.sidebar)
        self.sidebar_dock.setFeatures(
            QDockWidget.DockWidgetClosable | 
            QDockWidget.DockWidgetMovable |
            QDockWidget.DockWidgetFloatable
        )
        self.sidebar_dock.setAllowedAreas(
            Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea
        )
        self.addDockWidget(Qt.LeftDockWidgetArea, self.sidebar_dock)
        self._addDockButtonHints(
            self.sidebar_dock, "Images", reopen_shortcut="Shift+S"
        )
        

    def _buildLabelsDock(self):
        """Add the label-list dock on the right."""
        # Right sidebar
        self.label_list = LabelListWidget(self)
        self.label_dock = QDockWidget("Labels", self)
        self.label_dock.setObjectName("labels_dock")
        self.label_dock.setWidget(self.label_list)
        self.label_dock.setFeatures(
            QDockWidget.DockWidgetClosable | 
            QDockWidget.DockWidgetMovable |
            QDockWidget.DockWidgetFloatable
        )
        self.label_dock.setAllowedAreas(Qt.RightDockWidgetArea)
        self.addDockWidget(Qt.RightDockWidgetArea, self.label_dock)
        self._addDockButtonHints(
            self.label_dock, "Labels", reopen_shortcut="Shift+L"
        )
        

    def _addDockButtonHints(self, dock: QDockWidget, panel_name: str,
                            reopen_shortcut: str = ""):
        """Describe a dock's title-bar buttons on hover.

        Qt creates them icon-only and without a tooltip, so hovering explained
        nothing.  The float button's label has to follow the panel's state,
        because it either pops the panel out or puts it back into the window.
        """
        self._dock_panel_names[dock] = (panel_name, reopen_shortcut)
        dock.topLevelChanged.connect(self._refreshDockButtonHints)
        self._refreshDockButtonHints()

    def _refreshDockButtonHints(self, *_args):
        """(Re-)apply the dock buttons' tooltips and accessible names.

        A theme change re-polishes the title bar and Qt resets the accessible
        names it owns, so this runs again on every theme change as well as
        when a panel floats or docks.
        """
        for dock, (panel_name, reopen_shortcut) in (
            self._dock_panel_names.items()
        ):
            float_button = dock.findChild(
                QAbstractButton, "qt_dockwidget_floatbutton"
            )
            close_button = dock.findChild(
                QAbstractButton, "qt_dockwidget_closebutton"
            )
            if float_button is not None:
                if dock.isFloating():
                    tip = (f"Dock the {panel_name} panel back into the "
                           f"main window")
                else:
                    tip = (f"Detach the {panel_name} panel into a "
                           f"floating window")
                float_button.setToolTip(tip)
                float_button.setAccessibleName(tip)
            if close_button is not None:
                tip = f"Close the {panel_name} panel"
                if reopen_shortcut:
                    tip += f" (Ctrl+{reopen_shortcut} reopens it)"
                close_button.setToolTip(tip)
                close_button.setAccessibleName(tip)

    def _buildCanvasArea(self):
        """Add the scrollable canvas to the splitter."""
        # Canvas area. LabelMe 7.x requires a QScrollArea for panning,
        # scrolling and zooming to work.
        self.canvas = AnnotationCanvas()
        self.canvas_scroll_area = QScrollArea()
        self.canvas_scroll_area.setObjectName("canvas_scroll_area")
        self.canvas_scroll_area.setFrameShape(QFrame.NoFrame)
        self.canvas_scroll_area.setWidgetResizable(True)
        self.canvas_scroll_area.setWidget(self.canvas)
        self.main_splitter.addWidget(self.canvas_scroll_area)
        

    def _buildZoomToolbar(self):
        """Add the zoom controls on their own toolbar."""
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
        

    def _buildStatusBar(self):
        """Add the status bar."""
        # Status bar
        self.status_bar = AnnotationStatusBar(self)
        self.setStatusBar(self.status_bar)
        

    def _installWindowIcon(self):
        """Use the bundled app icon when it is present."""
        # Set window icon
        icon_path = PROJECT_ROOT / "annotation_engine" / "resources" / "icons" / "app.svg"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
    def setupConnections(self):
        """Setup signal-slot connections."""
        self._connectToolbar()
        self._connectSidebar()
        self._connectCanvas()
        self._connectLabelList()
        self._connectJobQueue()

    def _connectToolbar(self):
        """Wire the toolbar's requests to their handlers."""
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
        

    def _connectSidebar(self):
        """Wire the image grid and its on-demand thumbnails."""
        # Sidebar signals
        self.sidebar.imageSelected.connect(self.onImageSelected)
        self.sidebar.imageDoubleClicked.connect(self.onImageDoubleClicked)
        self.sidebar.selectionChanged.connect(self.onSelectionChanged)
        # Bulk actions from the grid's right-click menu.
        self.sidebar.splitReassignRequested.connect(
            self.reassignSplitForImages
        )
        self.sidebar.deleteImagesRequested.connect(self.deleteSelectedImages)
        # Thumbnails for remote (SSH) projects fetch images on demand.
        self.sidebar.setImageFetcher(self.ensure_local_image)
        self.sidebar.setPrefetchRequest(self._requestThumbnailPrefetch)
        self.sidebar.setThumbnailRequest(self._requestThumbnailDecode)
        

    def _connectCanvas(self):
        """Wire the canvas signals and the app-wide key filter."""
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
        

    def _connectLabelList(self):
        """Wire the label list, including its instance actions."""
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
        self.label_list.filterDuplicatesRequested.connect(
            self.filterImagesByLabel
        )
        self.canvas.setLabelColors(self.label_list.getLabelColors())
        

    def _connectJobQueue(self):
        """Wire the background job queue's progress signals."""
        # Job queue signals
        self.job_queue.jobStarted.connect(self.onJobStarted)
        self.job_queue.jobProgress.connect(self.onJobProgress)
        self.job_queue.jobFinished.connect(self.onJobFinished)
        self.job_queue.jobFailed.connect(self.onJobFailed)

    def setupMenuBar(self):
        """Create menu bar."""
        menubar = self.menuBar()
        self._buildFileMenu(menubar)
        self._buildEditMenu(menubar)
        self._buildToolsMenu(menubar)
        self._buildViewMenu(menubar)
        self._buildSettingsMenu(menubar)
        self._buildHelpMenu(menubar)

    def _buildFileMenu(self, menubar):
        """File: projects, import/export, sync, recent, quit."""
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
        

    def _buildEditMenu(self, menubar):
        """Edit: undo, redo, delete, select all."""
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
        

    def _buildToolsMenu(self, menubar):
        """Tools: annotation tools, auto annotate, converters."""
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
        

    def _buildViewMenu(self, menubar):
        """View: panels, image navigation, zoom."""
        # View menu
        view_menu = menubar.addMenu("&View")
        
        self.toggle_sidebar_action = QAction("Toggle Sidebar", self)
        self.toggle_sidebar_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.toggle_sidebar_action.setCheckable(True)
        self.toggle_sidebar_action.setChecked(True)
        self.toggle_sidebar_action.toggled.connect(self.toggleSidebar)
        view_menu.addAction(self.toggle_sidebar_action)

        self.toggle_labels_action = QAction("Toggle Labels Panel", self)
        self.toggle_labels_action.setShortcut(QKeySequence("Ctrl+Shift+L"))
        self.toggle_labels_action.setCheckable(True)
        self.toggle_labels_action.setChecked(True)
        self.toggle_labels_action.toggled.connect(self.toggleLabelsPanel)
        view_menu.addAction(self.toggle_labels_action)

        # Closing a panel with its own X must not leave the menu claiming the
        # panel is still open.
        for dock in (self.sidebar_dock, self.label_dock):
            dock.visibilityChanged.connect(self._syncPanelToggles)
        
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
        

    def _buildSettingsMenu(self, menubar):
        """Settings: the preferences dialog."""
        # Settings menu
        settings_menu = menubar.addMenu("&Settings")
        
        prefs_action = QAction("&Preferences...", self)
        prefs_action.setShortcut(QKeySequence("Ctrl+,"))
        prefs_action.triggered.connect(self.showSettings)
        settings_menu.addAction(prefs_action)
        

    def _buildHelpMenu(self, menubar):
        """Help: the about box."""
        # Help menu
        help_menu = menubar.addMenu("&Help")
        
        about_action = QAction("&About", self)
        about_action.triggered.connect(self.showAbout)
        help_menu.addAction(about_action)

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
        self._applyThumbnailSize()

    def _applyThumbnailSize(self):
        """Apply the stored grid thumbnail size to the image grid."""
        from annotation_engine.config import (
            DEFAULT_THUMBNAIL_SIZE, THUMBNAIL_SIZE_PRESETS,
        )
        try:
            value = int(
                QSettings().value("thumbnail_size", DEFAULT_THUMBNAIL_SIZE)
            )
        except (TypeError, ValueError):
            value = DEFAULT_THUMBNAIL_SIZE
        if value not in THUMBNAIL_SIZE_PRESETS:
            value = DEFAULT_THUMBNAIL_SIZE
        if self.sidebar is not None:
            self.sidebar.setThumbnailSize(value)

    def _onThemeChanged(self, name: str):
        """Refresh the parts that paint themselves instead of using QSS.

        Toolbar/sidebar icons are recoloured pixmaps and the image grid draws
        its own tiles, so neither follows a stylesheet change on its own.  The
        re-polish also resets the dock title buttons' accessible names.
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
        self._refreshDockButtonHints()
    
    # View toggles
    def toggleSidebar(self, visible: bool):
        if self.sidebar_dock is not None:
            self.sidebar_dock.setVisible(visible)
    
    def toggleLabelsPanel(self, visible: bool):
        if self.label_dock is not None:
            self.label_dock.setVisible(visible)

    def _syncPanelToggles(self, *_args):
        """Reflect the docks' real visibility in the View menu.

        Closing a panel with its title-bar X never touches the menu action, so
        without this the check mark kept claiming the panel was still open and
        the first click on it appeared to do nothing.
        """
        for action, dock in (
            (getattr(self, "toggle_sidebar_action", None), self.sidebar_dock),
            (getattr(self, "toggle_labels_action", None), self.label_dock),
        ):
            if action is None or dock is None:
                continue
            visible = not dock.isHidden()
            if action.isChecked() == visible:
                continue
            action.blockSignals(True)
            action.setChecked(visible)
            action.blockSignals(False)
    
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
        self._applyThumbnailSize()
        # restoreState may have hidden a panel; make the menu agree with it.
        self._syncPanelToggles()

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
        self._stopThumbnailLoader()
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
