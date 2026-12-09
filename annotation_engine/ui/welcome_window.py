"""
AnnotationEngine Desktop - Welcome Window
"""
import os
from pathlib import Path
from typing import Optional, List

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QMessageBox, QFrame, QScrollArea, QSizePolicy, QWidget
)
from PySide6.QtCore import Qt, Signal, Slot, QSize
from PySide6.QtGui import QIcon, QFont, QPixmap

from annotation_engine.config import (
    APP_NAME, APP_VERSION, PROJECTS_DIR, DEFAULT_SETTINGS
)
from annotation_engine.core.database import (
    get_database, get_all_projects, get_project, get_recent_projects, add_recent_project
)
from annotation_engine.ui.dialogs.project_dialog import ProjectDialog

# Project root for logo (go up 3 levels from annotation_engine/ui/welcome_window.py)
PROJECT_ROOT = Path(__file__).parent.parent.parent

# Asset paths
ASSETS_DIR = PROJECT_ROOT / "annotation_engine" / "resources" / "assets"

# Recent-project row styling.  Rows live in a plain QVBoxLayout so their height
# follows the wrapped text; a fixed height used to clip long paths.
RECENT_ROW_STYLE = """
    QFrame#recentRow {
        background-color: transparent;
        border-bottom: 1px solid #f3f4f6;
    }
    QFrame#recentRow:hover {
        background-color: #f9fafb;
    }
"""


class RecentProjectRow(QFrame):
    """One clickable row in the recent-projects list."""

    def __init__(self, project: dict, on_open, on_delete, parent=None):
        super().__init__(parent)
        self.setObjectName("recentRow")
        self.setStyleSheet(RECENT_ROW_STYLE)
        self.setMinimumHeight(72)
        self.setCursor(Qt.PointingHandCursor)

        self.project_id = project['id']
        self._on_open = on_open

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 12, 18, 12)
        layout.setSpacing(16)

        info = QWidget()
        info.setStyleSheet("background: transparent;")
        info_layout = QVBoxLayout(info)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(4)

        name_label = QLabel(project['name'])
        name_label.setStyleSheet(
            "font-weight: 600; color: #111827; font-size: 15px;"
        )
        name_label.setWordWrap(True)
        name_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        info_layout.addWidget(name_label)

        path_label = QLabel(project['base_path'])
        path_label.setStyleSheet("color: #6b7280; font-size: 13px;")
        path_label.setWordWrap(True)
        path_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        info_layout.addWidget(path_label)

        layout.addWidget(info, 1)

        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setFixedSize(76, 32)
        self.delete_btn.setCursor(Qt.PointingHandCursor)
        self.delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #fef2f2;
                color: #dc2626;
                border: 1px solid #fecaca;
                border-radius: 6px;
                font-size: 12px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #fee2e2;
                border-color: #fca5a5;
            }
            QPushButton:pressed {
                background-color: #fecaca;
            }
        """)
        self.delete_btn.clicked.connect(lambda: on_delete(self.project_id))
        layout.addWidget(self.delete_btn, alignment=Qt.AlignVCenter)

    def mouseDoubleClickEvent(self, event):
        self._on_open(self.project_id)


class WelcomeWindow(QDialog):
    """Welcome window shown on application startup."""
    
    projectSelected = Signal(int)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.setWindowTitle(f"Welcome to {APP_NAME}")
        self.setModal(True)
        self.resize(1040, 700)
        self.setWindowFlags(
            Qt.Dialog | Qt.WindowTitleHint | Qt.WindowCloseButtonHint
            | Qt.WindowMaximizeButtonHint
        )
        
        self.selected_project_id: Optional[int] = None
        self.selected_project_path: Optional[str] = None
        self.quit_requested: bool = False
        # (project_id, row widget) for the rows currently shown.
        self.recent_rows: List[tuple] = []
        
        self.setupUI()
        self.loadRecentProjects()
        
        # Derive the height minimum from the layout.  A fixed minimum shorter
        # than the content lets QBoxLayout shrink the list below its own floor
        # and paint the footer row on top of it.
        self.setMinimumWidth(900)
        self.setMinimumHeight(self.layout().minimumSize().height())
    
    def setupUI(self):
        # Main layout - generous margins and spacing
        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 28, 36, 20)
        layout.setSpacing(16)
        
        # ===== TWO COLUMNS: BRAND + ACTIONS | RECENT PROJECTS =====
        columns = QHBoxLayout()
        columns.setSpacing(36)
        
        left_column = QVBoxLayout()
        left_column.setSpacing(12)
        
        # ----- LOGO SECTION (own space) -----
        self.logo_label = QLabel()
        self.logo_label.setFixedSize(240, 160)
        self.logo_label.setAlignment(Qt.AlignCenter)
        self.logo_label.setStyleSheet("""
            QLabel {
                background-color: transparent;
            }
        """)
        logo_path = ASSETS_DIR / "logo.png"
        if logo_path.exists():
            pixmap = QPixmap(str(logo_path))
            scaled = pixmap.scaled(240, 160, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.logo_label.setPixmap(scaled)
        else:
            self.logo_label.setStyleSheet("""
                QLabel {
                    background-color: #3b82f6;
                    border-radius: 80px;
                    color: white;
                    font-size: 56px;
                    font-weight: bold;
                }
            """)
            self.logo_label.setText("AE")
        
        logo_container = QWidget()
        logo_layout = QVBoxLayout(logo_container)
        logo_layout.setAlignment(Qt.AlignCenter)
        logo_layout.setContentsMargins(0, 5, 0, 5)
        logo_layout.addWidget(self.logo_label, alignment=Qt.AlignCenter)
        left_column.addWidget(logo_container)
        
        # ----- APP NAME SECTION (own space) -----
        app_name = QLabel(APP_NAME)
        app_name.setAlignment(Qt.AlignCenter)
        app_name.setStyleSheet("font-size: 26px; font-weight: 700; color: #111827;")
        left_column.addWidget(app_name)
        
        # ----- VERSION/TAGLINE SECTION (own space) -----
        version_tagline = QLabel(f"v{APP_VERSION}  •  Hybrid Image Annotation")
        version_tagline.setAlignment(Qt.AlignCenter)
        version_tagline.setStyleSheet("font-size: 13px; color: #6b7280;")
        left_column.addWidget(version_tagline)
        
        # ----- SEPARATOR -----
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setFrameShadow(QFrame.Sunken)
        separator.setStyleSheet("color: #e5e7eb;")
        left_column.addWidget(separator)
        
        # ----- ACTION BUTTONS SECTION -----
        self.create_btn = QPushButton("Create New Project")
        self.create_btn.setFixedHeight(46)
        self.create_btn.setStyleSheet("""
            QPushButton {
                background-color: #3b82f6;
                color: white;
                border: none;
                border-radius: 10px;
                font-size: 16px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #2563eb; }
            QPushButton:pressed { background-color: #1d4ed8; }
        """)
        self.create_btn.clicked.connect(self.createNewProject)
        left_column.addWidget(self.create_btn)
        
        self.open_btn = QPushButton("Open Existing Project")
        self.open_btn.setFixedHeight(46)
        self.open_btn.setStyleSheet("""
            QPushButton {
                background-color: #f3f4f6;
                color: #374151;
                border: 1px solid #d1d5db;
                border-radius: 10px;
                font-size: 16px;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #e5e7eb; border-color: #9ca3af; }
            QPushButton:pressed { background-color: #d1d5db; }
        """)
        self.open_btn.clicked.connect(self.openExistingProject)
        left_column.addWidget(self.open_btn)
        
        self.ssh_btn = QPushButton("Connect via SSH")
        self.ssh_btn.setFixedHeight(46)
        self.ssh_btn.setStyleSheet("""
            QPushButton {
                background-color: #f3f4f6;
                color: #374151;
                border: 1px solid #d1d5db;
                border-radius: 10px;
                font-size: 16px;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #e5e7eb; border-color: #9ca3af; }
            QPushButton:pressed { background-color: #d1d5db; }
        """)
        self.ssh_btn.clicked.connect(self.connectSSH)
        left_column.addWidget(self.ssh_btn)
        
        # Keep the brand block vertically centred next to the list.
        left_column.addStretch(1)
        
        left_panel = QWidget()
        left_panel.setLayout(left_column)
        left_panel.setFixedWidth(400)
        columns.addWidget(left_panel)
        
        # ----- RECENT PROJECTS SECTION -----
        right_column = QVBoxLayout()
        right_column.setSpacing(10)
        
        recent_label = QLabel("Recent Projects")
        recent_label.setStyleSheet("font-size: 15px; font-weight: 600; color: #374151;")
        right_column.addWidget(recent_label)
        
        # A scroll area rather than a QListWidget: the rows are ordinary
        # widgets laid out by a QVBoxLayout, so a wrapped path grows its row
        # instead of being clipped by a fixed item size hint.
        self.recent_scroll = QScrollArea()
        self.recent_scroll.setWidgetResizable(True)
        self.recent_scroll.setFrameShape(QFrame.NoFrame)
        self.recent_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.recent_scroll.setStyleSheet("""
            QScrollArea {
                border: 1px solid #e5e7eb;
                border-radius: 10px;
                background-color: white;
            }
            QScrollArea > QWidget > QWidget {
                background-color: white;
            }
        """)
        
        self.recent_container = QWidget()
        self.recent_container.setObjectName("recentContainer")
        self.recent_container.setStyleSheet(
            "QWidget#recentContainer { background-color: white; }"
        )
        self.recent_layout = QVBoxLayout(self.recent_container)
        self.recent_layout.setContentsMargins(0, 0, 0, 0)
        self.recent_layout.setSpacing(0)
        self.recent_layout.addStretch(1)
        self.recent_scroll.setWidget(self.recent_container)
        right_column.addWidget(self.recent_scroll, 1)  # Stretch
        
        right_panel = QWidget()
        right_panel.setLayout(right_column)
        right_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        columns.addWidget(right_panel, 1)
        
        layout.addLayout(columns, 1)
        
        # ===== FOOTER (own section, below both columns) =====
        footer_separator = QFrame()
        footer_separator.setFrameShape(QFrame.HLine)
        footer_separator.setFrameShadow(QFrame.Sunken)
        footer_separator.setStyleSheet("color: #e5e7eb;")
        layout.addWidget(footer_separator)
        
        bottom_layout = QHBoxLayout()
        
        has_active_project = bool(self.parent() and getattr(self.parent(), 'current_project_id', None))
        if has_active_project:
            back_btn = QPushButton("← Back to Current Project")
            back_btn.setStyleSheet("""
                QPushButton {
                    background-color: #f3f4f6;
                    color: #374151;
                    border: 1px solid #d1d5db;
                    border-radius: 8px;
                    padding: 8px 16px;
                    font-size: 13px;
                    font-weight: 500;
                }
                QPushButton:hover { background-color: #e5e7eb; border-color: #9ca3af; }
                QPushButton:pressed { background-color: #d1d5db; }
            """)
            back_btn.clicked.connect(self.reject)
            bottom_layout.addWidget(back_btn)
        
        bottom_layout.addStretch()
        
        settings_btn = QPushButton("Settings")
        settings_btn.setStyleSheet("""
            QPushButton {
                background: transparent;
                color: #6b7280;
                border: none;
                padding: 8px 16px;
                font-size: 13px;
            }
            QPushButton:hover { color: #3b82f6; }
        """)
        settings_btn.clicked.connect(self.openSettings)
        bottom_layout.addWidget(settings_btn)
        
        quit_btn = QPushButton("Quit Application" if has_active_project else "Quit")
        quit_btn.setStyleSheet("""
            QPushButton {
                background: transparent;
                color: #ef4444;
                border: none;
                padding: 8px 16px;
                font-size: 13px;
            }
            QPushButton:hover { color: #dc2626; }
        """)
        def handleQuit():
            self.quit_requested = True
            self.reject()
        quit_btn.clicked.connect(handleQuit)
        bottom_layout.addWidget(quit_btn)
        
        layout.addLayout(bottom_layout)
    
    def openProject(self, pid: int):
        """Open a project by ID and close the welcome dialog."""
        self.selected_project_id = pid
        add_recent_project(pid)
        self.accept()

    def _clearRecentRows(self):
        """Remove every row widget, leaving only the trailing stretch."""
        for _, row in self.recent_rows:
            self.recent_layout.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self.recent_rows = []
        
        # Also drop the empty-state placeholder, if any.
        while self.recent_layout.count() > 1:
            item = self.recent_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
    
    def loadRecentProjects(self):
        """Load recent projects from settings."""
        self._clearRecentRows()
        
        recent_ids = get_recent_projects()
        found_any = False
        
        if recent_ids:
            for pid in recent_ids[:10]:
                project = get_project(pid)
                if not project:
                    continue
                found_any = True
                row = RecentProjectRow(
                    project, self.openProject, self.deleteProject
                )
                # Insert before the trailing stretch.
                self.recent_layout.insertWidget(
                    self.recent_layout.count() - 1, row
                )
                self.recent_rows.append((pid, row))
        
        if not found_any:
            placeholder = QLabel("No recent projects")
            placeholder.setStyleSheet("color: gray; padding: 12px 18px;")
            self.recent_layout.insertWidget(0, placeholder)
    
    def recentProjectCount(self) -> int:
        """Number of project rows currently displayed."""
        return len(self.recent_rows)
    
    @Slot()
    def createNewProject(self):
        """Open create project dialog."""
        dialog = ProjectDialog(self, mode="create")
        if dialog.exec() == QDialog.Accepted:
            name = dialog.projectName()
            base_path = dialog.basePath()
            description = dialog.description()
            
            from annotation_engine.core.database import create_project
            project_id = create_project(name, base_path, description)
            
            self.openProject(project_id)
    
    @Slot()
    def openExistingProject(self):
        """Open existing project via directory picker."""
        path = QFileDialog.getExistingDirectory(
            self, "Open Project", str(PROJECTS_DIR)
        )
        if path:
            projects = get_all_projects()
            for p in projects:
                if p['base_path'] == path:
                    self.openProject(p['id'])
                    return
            
            QMessageBox.warning(
                self, "Not a Project",
                "The selected folder is not an AnnotationEngine project.\n"
                "Please select a valid project directory."
            )

    @Slot()
    def connectSSH(self):
        """Create a remote project from images on an SSH server."""
        from annotation_engine.ui.dialogs.ssh_import import SSHImportDialog

        dialog = SSHImportDialog(self)
        if dialog.exec() and dialog.project_id:
            self.openProject(dialog.project_id)
    
    @Slot()
    def openSettings(self):
        """Open settings dialog."""
        from annotation_engine.ui.dialogs.settings_dialog import SettingsDialog
        dialog = SettingsDialog(self)
        dialog.exec()
    
    @Slot(int)
    def deleteProject(self, project_id: int):
        """Delete a project with confirmation."""
        project = get_project(project_id)
        if not project:
            return
        
        reply = QMessageBox.question(
            self, "Delete Project",
            f"Are you sure you want to delete '{project['name']}'?\n\n"
            f"This will permanently delete the project folder:\n{project['base_path']}\n\n"
            f"This action cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            from annotation_engine.core.database import delete_project
            if delete_project(project_id):
                # Refresh the list
                self.loadRecentProjects()
                QMessageBox.information(self, "Deleted", "Project deleted successfully.")
            else:
                QMessageBox.critical(self, "Error", "Failed to delete project.")
    
    def getSelectedProjectId(self) -> Optional[int]:
        """Return selected project ID."""
        return self.selected_project_id
