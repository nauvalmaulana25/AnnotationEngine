"""
AnnotationEngine Desktop - Annotation Toolbar
"""
from typing import Optional

from PySide6.QtWidgets import (
    QToolBar, QWidget, QHBoxLayout, QPushButton, QLabel,
    QComboBox, QSpinBox, QWidgetAction, QSizePolicy
)
from PySide6.QtCore import Signal, Slot, Qt, QSize, QSignalBlocker
from PySide6.QtGui import QAction

from annotation_engine.config import TOOL_NAMES, SHORTCUTS, COLORS
from annotation_engine.ui.icons import themed_icon
from annotation_engine.ui.theme import set_role


class AnnotationToolbar(QToolBar):
    """Main annotation toolbar with tools and actions."""
    
    # Signals
    toolChanged = Signal(str)
    importImagesRequested = Signal()
    importLabelsRequested = Signal()
    exportRequested = Signal()
    syncRequested = Signal()
    autoAnnotateRequested = Signal()
    autoSegmentToggled = Signal(bool)
    convertToBBoxRequested = Signal()
    undoRequested = Signal()
    redoRequested = Signal()
    deleteRequested = Signal()
    selectImagesToggled = Signal(bool)
    backupToggled = Signal(bool)
    welcomeRequested = Signal()
    
    def __init__(self, parent=None):
        super().__init__("Annotation Toolbar", parent)
        
        self.setMovable(False)
        self.setFloatable(False)
        self.setIconSize(QSize(24, 24))
        
        self.current_tool = "select"
        self.project_loaded = False
        # (action, icon name) pairs, re-tinted when the theme changes.
        self._icon_actions = []
        
        self.setupUI()
    
    def setupUI(self):
        # Tool group
        self.tool_actions = {}
        
        tools = [
            ("select", "Select", "V", "mouse-pointer"),
            ("bbox", "Bounding Box", "B", "square"),
            ("polygon", "Polygon", "P", "polygon"),
            ("keypoint", "Keypoint", "K", "map-pin"),
            ("obb", "Oriented Box", "O", "oriented-rectangle"),
        ]
        
        for tool_id, label, shortcut, icon_name in tools:
            action = self._iconAction(f"{icon_name}.svg", label)
            # The Tools menu owns the shortcut; duplicating it here makes Qt
            # report an ambiguous shortcut overload and fires neither action.
            action.setCheckable(True)
            action.setToolTip(f"{label} ({shortcut})")
            action.setData(tool_id)
            action.triggered.connect(lambda checked, t=tool_id: self.onToolAction(t))
            self.addAction(action)
            self.tool_actions[tool_id] = action
        
        self.tool_actions["select"].setChecked(True)

        # Auto-Segment: changes what the bbox tool produces, so it sits with
        # the drawing tools rather than among the file actions.
        self.auto_segment_action = self._iconAction("auto-segment.svg", "Auto-Segment")
        self.auto_segment_action.setCheckable(True)
        self.auto_segment_action.setToolTip(
            "Turn each new bounding box into a segment automatically"
        )
        self.auto_segment_action.toggled.connect(self.autoSegmentToggled)
        self.addAction(self.auto_segment_action)

        # Convert to BBox: the inverse of Auto-Segment, applied to a selection.
        self.convert_to_bbox_action = self._iconAction("convert-to-bbox.svg", "Convert to BBox…")
        self.convert_to_bbox_action.setToolTip(
            "Replace segments with their bounding boxes (choose a scope)"
        )
        self.convert_to_bbox_action.setEnabled(False)
        self.convert_to_bbox_action.triggered.connect(
            self.convertToBBoxRequested
        )
        self.addAction(self.convert_to_bbox_action)

        # Auto-annotate: it creates shapes like the tools above, so it belongs
        # in the tool group rather than between Export and Save.
        auto_annotate_action = self._iconAction("sparkles.svg", "Auto Annotate")
        auto_annotate_action.setToolTip("Auto Annotate (Ctrl+Shift+A)")
        auto_annotate_action.triggered.connect(self.autoAnnotateRequested)
        self.addAction(auto_annotate_action)
        
        self.addSeparator()
        
        # Import/Export actions
        import_images_action = self._iconAction("image-plus.svg", "Import Images")
        import_images_action.setToolTip("Import Images (Ctrl+I)")
        import_images_action.triggered.connect(self.importImagesRequested)
        self.addAction(import_images_action)
        
        import_labels_action = self._iconAction("tags.svg", "Import Labels")
        import_labels_action.setToolTip("Import Labels")
        import_labels_action.triggered.connect(self.importLabelsRequested)
        self.addAction(import_labels_action)

        # Backup: one project-wide switch next to the two import actions,
        # because it decides what those imports write. Checked means imports
        # are copied into the project folder; unchecked means they live only
        # in the database.
        self.backup_action = self._iconAction("database.svg", "Backup")
        self.backup_action.setCheckable(True)
        self.backup_action.setChecked(True)
        self.backup_action.setToolTip(self._backupTooltip(True))
        self.backup_action.toggled.connect(self._onBackupToggled)
        self.addAction(self.backup_action)
        
        self.addSeparator()
        
        export_action = self._iconAction("download.svg", "Export Dataset")
        export_action.setToolTip("Export Dataset (Ctrl+E)")
        export_action.triggered.connect(self.exportRequested)
        self.addAction(export_action)
        
        # SSH-only: hidden entirely for local projects (see setSshMode).
        self.sync_action = self._iconAction("upload-cloud.svg", "Sync to SSH")
        self.sync_action.setToolTip("Upload annotations and a database snapshot to the server")
        self.sync_action.triggered.connect(self.syncRequested)
        self.sync_action.setVisible(False)
        self.addAction(self.sync_action)
        
        self.addSeparator()
        
        # Undo/Redo (menu actions own the keyboard shortcuts)
        self.undo_action = self._iconAction("undo.svg", "Undo")
        self.undo_action.setToolTip("Undo (Ctrl+Z)")
        self.undo_action.setEnabled(False)
        self.undo_action.triggered.connect(self.undoRequested)
        self.addAction(self.undo_action)
        
        self.redo_action = self._iconAction("redo.svg", "Redo")
        self.redo_action.setToolTip("Redo (Ctrl+Shift+Z)")
        self.redo_action.setEnabled(False)
        self.redo_action.triggered.connect(self.redoRequested)
        self.addAction(self.redo_action)

        self.delete_action = self._iconAction("trash.svg", "Delete")
        self.delete_action.setToolTip("Delete selected shapes (Del)")
        self.delete_action.setEnabled(False)
        self.delete_action.triggered.connect(self.deleteRequested)
        self.addAction(self.delete_action)

        # Select Images: turns plain clicks on the image grid into
        # add/remove-selection toggles instead of opening the image.
        self.select_images_action = self._iconAction("select-images.svg", "Select Images")
        self.select_images_action.setCheckable(True)
        self.select_images_action.setToolTip(
            "Select images for batch tools without opening them"
        )
        self.select_images_action.setEnabled(False)
        self.select_images_action.toggled.connect(self.selectImagesToggled)
        self.addAction(self.select_images_action)
        
        self.addSeparator()
        
        # Selection count label
        self.selection_label = QLabel("0 selected")
        self.selection_label.setMinimumWidth(100)
        self.addWidget(self.selection_label)
        
        # Spacer
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.addWidget(spacer)
        
        self.addSeparator()
        
        # Welcome / Project screen action
        self.welcome_action = self._iconAction("home.svg", "Welcome Screen")
        self.welcome_action.setToolTip("Return to Welcome Screen (Ctrl+Shift+W)")
        self.welcome_action.triggered.connect(self.welcomeRequested)
        self.addAction(self.welcome_action)
    
    def _iconAction(self, icon_name: str, text: str) -> QAction:
        """A QAction whose icon is re-tinted with the active theme."""
        action = QAction(themed_icon(icon_name), text, self)
        self._icon_actions.append((action, icon_name))
        return action

    def refreshIcons(self):
        """Re-render every action icon for the current theme.

        Icon pixmaps are tinted at load time, so a theme switch has to rebuild
        them; a stylesheet cannot recolour an SVG.
        """
        for action, icon_name in self._icon_actions:
            action.setIcon(themed_icon(icon_name))

    def onToolAction(self, tool_id: str):
        """Handle tool action triggered."""
        # Update checked state
        for tid, action in self.tool_actions.items():
            action.setChecked(tid == tool_id)
        
        self.toolChanged.emit(tool_id)
    
    def setTool(self, tool_id: str):
        """Set current tool programmatically."""
        if tool_id not in self.tool_actions:
            return
        # The tools are exclusive, so clear the siblings here too: menu items
        # and shortcuts reach this path without going through onToolAction.
        for tid, action in self.tool_actions.items():
            action.setChecked(tid == tool_id)
    
    def setProjectLoaded(self, loaded: bool):
        """Update UI for project loaded state."""
        self.project_loaded = loaded
        
        # Enable/disable actions based on project state. Undo/redo stay under
        # the canvas history signal so they cannot be wrongly re-enabled.
        for action in self.actions():
            if action.data() in TOOL_NAMES:
                action.setEnabled(loaded)
        self.auto_segment_action.setEnabled(loaded)
        self.convert_to_bbox_action.setEnabled(loaded)
        self.select_images_action.setEnabled(loaded)
        self.backup_action.setEnabled(loaded)
        if not loaded:
            self.undo_action.setEnabled(False)
            self.redo_action.setEnabled(False)
            self.delete_action.setEnabled(False)
            self.select_images_action.setChecked(False)

    def setSelectImages(self, enabled: bool):
        """Reflect the selection mode without re-emitting the toggle."""
        blocker = QSignalBlocker(self.select_images_action)
        self.select_images_action.setChecked(bool(enabled))
        del blocker

    def isSelectImagesEnabled(self) -> bool:
        return self.select_images_action.isChecked()

    # ------------------------------------------------------------------
    # Backup toggle
    # ------------------------------------------------------------------
    @staticmethod
    def _backupTooltip(enabled: bool) -> str:
        if enabled:
            return ("Backup on — imported images and label files are copied "
                    "into the project folder")
        return ("Backup off — imported images and labels are stored only in "
                "the database")

    def _onBackupToggled(self, checked: bool):
        self.backup_action.setToolTip(self._backupTooltip(checked))
        self.backupToggled.emit(bool(checked))

    def setBackupEnabled(self, enabled: bool):
        """Reflect the project's stored choice without re-emitting."""
        blocker = QSignalBlocker(self.backup_action)
        self.backup_action.setChecked(bool(enabled))
        del blocker
        self.backup_action.setToolTip(self._backupTooltip(bool(enabled)))

    def isBackupEnabled(self) -> bool:
        return self.backup_action.isChecked()

    def setBackupBusy(self, busy: bool):
        """Lock the toggle while its background move is running."""
        self.backup_action.setEnabled(not busy and self.project_loaded)

    def setAutoSegment(self, enabled: bool):
        """Reflect the stored Auto-Segment preference without re-emitting."""
        blocker = QSignalBlocker(self.auto_segment_action)
        self.auto_segment_action.setChecked(bool(enabled))
        del blocker

    def isAutoSegmentEnabled(self) -> bool:
        return self.auto_segment_action.isChecked()

    def setConvertToBBoxEnabled(self, enabled: bool):
        """Enable the Convert to BBox action for the current selection."""
        self.convert_to_bbox_action.setEnabled(
            bool(enabled) and self.project_loaded
        )
    
    def setSshMode(self, enabled: bool):
        """Show the Sync button only for SSH (remote) projects."""
        self.sync_action.setVisible(bool(enabled))
    
    def setSelectionCount(self, count: int):
        """Update selection count label."""
        if count > 0:
            self.selection_label.setText(f"{count} selected")
            set_role(self.selection_label, "accent")
        else:
            self.selection_label.setText("0 selected")
            set_role(self.selection_label, "muted")
    
    def setUndoRedoEnabled(self, can_undo: bool, can_redo: bool):
        """Update undo/redo enabled state."""
        self.undo_action.setEnabled(can_undo and self.project_loaded)
        self.redo_action.setEnabled(can_redo and self.project_loaded)

    def setDeleteEnabled(self, enabled: bool):
        """Enable or disable the Delete action."""
        self.delete_action.setEnabled(enabled and self.project_loaded)
