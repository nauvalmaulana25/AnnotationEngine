"""Opening, creating and closing projects."""

import logging
from typing import List
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QDialog
from PySide6.QtCore import QSettings, Signal, Slot, QThread, QObject
from annotation_engine.config import (
    APP_NAME, APP_VERSION, PROJECTS_DIR, TOOL_NAMES,
)
from annotation_engine.core.database import (
    create_project, get_project, get_all_projects, get_project_images,
    get_image, get_annotation, add_recent_project, get_project_labels,
    get_project_annotations, get_last_image_id,
)
from annotation_engine.core.image_store import purge_cache
from annotation_engine.ui.dialogs.project_dialog import ProjectDialog
from annotation_engine.ui.dialogs.import_images import ImportImagesDialog
from annotation_engine.ui.dialogs.import_labels import ImportLabelsDialog
from annotation_engine.ui.welcome_window import WelcomeWindow

logger = logging.getLogger(__name__)


class ProjectMixin:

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
        self._stopThumbnailLoader()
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

    def _syncGridImageMetadata(self, rows=None):
        """Refresh the grid's in-memory image rows from the database.

        Dimensions are backfilled and ``has_annotation`` is set by background
        jobs (e.g. an SSH fetch or an auto-annotate run on non-open images).
        The grid holds its own copies of those rows, so without this its
        overlays scale against missing dimensions and the annotated badge stays
        off until the project is reloaded.
        """
        if not self.current_project_id:
            return
        if rows is None:
            rows = get_project_images(self.current_project_id)
        if rows:
            self.sidebar.updateImageMetadata(rows)

    def _syncGridAnnotations(self):
        """Reload saved annotations and label metadata into the grid overlays."""
        if not self.current_project_id:
            return
        self._syncGridImageMetadata()
        annotations = get_project_annotations(self.current_project_id)
        colors, visibility = self._gridLabelMeta()
        self.sidebar.setAnnotationData(
            annotations=annotations,
            label_colors=colors,
            label_visibility=visibility,
        )
        self._updateEmptyProjectBanner()
