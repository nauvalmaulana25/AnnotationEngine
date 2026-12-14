"""
AnnotationEngine Desktop - Label List Widget
"""
from typing import List, Dict, Optional, Tuple

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTreeWidget, QTreeWidgetItem,
    QPushButton, QLabel, QLineEdit, QColorDialog, QMenu, QInputDialog
)
from PySide6.QtCore import Signal, Slot, Qt, QSize, QSignalBlocker, QPoint, QEvent
from PySide6.QtGui import QColor, QPixmap, QPainter, QBrush
from PySide6.QtWidgets import QGraphicsOpacityEffect

from annotation_engine.config import ANNOTATION_COLORS
from annotation_engine.ui.icons import themed_icon
from annotation_engine.ui.theme import current_theme, set_role


class LabelItemWidget(QWidget):
    """Widget for a single label in the list."""

    colorChanged = Signal(str, str)
    visibilityChanged = Signal(str, bool)
    contextMenuRequested = Signal(str, QPoint)
    obbRotateRequested = Signal(str, int)   # label, +90 / -90

    def __init__(self, label: str, color: str, visible: bool = True, parent=None):
        super().__init__(parent)
        
        self.label = label
        self.color = color
        self.visible = visible
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(8)
        
        # Visibility toggle (eye icon)
        self.visible_cb = QPushButton()
        self.visible_cb.setCheckable(True)
        self.visible_cb.setFlat(True)
        self.visible_cb.setFixedSize(22, 22)
        self.visible_cb.setIconSize(QSize(16, 16))
        # Override the global flat-button padding so the icon is not clipped.
        self.visible_cb.setStyleSheet(
            "QPushButton { padding: 0; border: none; background: transparent;"
            " min-height: 0; min-width: 0; }"
            "QPushButton:hover { background-color: rgba(127, 127, 127, 0.18);"
            " border-radius: 4px; }"
        )
        self.visible_cb.setChecked(visible)
        self._updateVisibilityIcon()
        self.visible_cb.toggled.connect(self.onVisibilityChanged)
        layout.addWidget(self.visible_cb)
        
        # Color indicator
        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(20, 20)
        self._applyColourSwatch(color)
        self.color_btn.clicked.connect(self.onColorClicked)
        layout.addWidget(self.color_btn)
        
        # Label name (wrap instead of hard-clipping long names)
        self.label_text = QLabel(label)
        self.label_text.setTextFormat(Qt.TextFormat.PlainText)
        self.label_text.setWordWrap(True)
        self.label_text.setStyleSheet("font-weight: 500;")
        self.label_text.setToolTip(label)
        self.label_text.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        layout.addWidget(self.label_text, 1)
        
        # Shape count
        self.count_label = QLabel("0")
        set_role(self.count_label, "muted")
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.count_label)

        # Oriented-box direction controls.  Only shown for labels that actually
        # hold oriented rectangles on this image, so plain bbox/polygon labels
        # keep their usual compact row.
        self.rotate_ccw_btn = self._makeRotateButton(
            "rotate-ccw.svg", "Turn the box arrow anticlockwise 90°", -90
        )
        self.rotate_cw_btn = self._makeRotateButton(
            "rotate-cw.svg", "Turn the box arrow clockwise 90°", 90
        )
        layout.addWidget(self.rotate_ccw_btn)
        layout.addWidget(self.rotate_cw_btn)

        # Right-clicking any child (including the buttons, which swallow
        # context menu events) still opens the row's context menu.
        for child in (
            self.visible_cb, self.color_btn, self.label_text, self.count_label,
            self.rotate_ccw_btn, self.rotate_cw_btn,
        ):
            child.installEventFilter(self)

        # Dimming (labels absent from the current image) via opacity.
        self._opacity = QGraphicsOpacityEffect(self)
        self._opacity.setOpacity(1.0)
        self.setGraphicsEffect(self._opacity)

    def _makeRotateButton(self, icon_name: str, tip: str, degrees: int):
        """Build one of the OBB arrow-rotation buttons (hidden by default)."""
        button = QPushButton()
        button.setFlat(True)
        button.setFixedSize(22, 22)
        button.setIconSize(QSize(16, 16))
        button.setStyleSheet(
            "QPushButton { padding: 0; border: none; background: transparent;"
            " min-height: 0; min-width: 0; }"
            "QPushButton:hover { background-color: rgba(127, 127, 127, 0.18);"
            " border-radius: 4px; }"
        )
        button.setIcon(themed_icon(icon_name, size=16))
        button.setToolTip(tip)
        button.setVisible(False)
        button.clicked.connect(
            lambda checked=False, d=degrees: self.obbRotateRequested.emit(
                self.label, d
            )
        )
        return button

    def setObbControlsVisible(self, visible: bool):
        """Show the arrow-rotation buttons only for oriented-box labels."""
        visible = bool(visible)
        self.rotate_ccw_btn.setVisible(visible)
        self.rotate_cw_btn.setVisible(visible)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.ContextMenu:
            self.contextMenuRequested.emit(self.label, event.globalPos())
            return True
        return super().eventFilter(obj, event)

    def contextMenuEvent(self, event):
        self.contextMenuRequested.emit(self.label, event.globalPos())
        event.accept()
    
    def _applyColourSwatch(self, color: str):
        """Paint the colour chip, keeping its border theme-aware."""
        border = current_theme().border_strong
        self.color_btn.setStyleSheet(
            f"QPushButton {{ background-color: {color};"
            f" border: 1px solid {border}; border-radius: 3px; }}"
        )

    def refreshTheme(self):
        """Re-tint the row icons and the colour chip after a theme change."""
        self._applyColourSwatch(self.color)
        self._updateVisibilityIcon()
        for button, name in (
            (self.rotate_ccw_btn, "rotate-ccw.svg"),
            (self.rotate_cw_btn, "rotate-cw.svg"),
        ):
            button.setIcon(themed_icon(name, size=16))

    def _updateVisibilityIcon(self):
        """Swap the eye icon to match the current visibility."""
        icon_name = "eye.svg" if self.visible else "eye-off.svg"
        self.visible_cb.setIcon(themed_icon(icon_name, size=16))
        self.visible_cb.setToolTip(
            "Hide label shapes" if self.visible else "Show label shapes"
        )

    def onVisibilityChanged(self, checked: bool):
        """Handle visibility toggle."""
        self.visible = checked
        self._updateVisibilityIcon()
        self.visibilityChanged.emit(self.label, checked)

    def onColorClicked(self):
        """Handle color change."""
        color = QColorDialog.getColor(QColor(self.color), self, "Choose Label Color")
        if color.isValid():
            self.color = color.name()
            self._applyColourSwatch(self.color)
            self.colorChanged.emit(self.label, self.color)
    
    def setCount(self, count: int):
        """Update shape count and dim the row when the label is absent."""
        self.count_label.setText(str(count))
        self.setDimmed(count == 0)

    def setDimmed(self, dimmed: bool):
        """Dim the row when its label has no shapes in the current image."""
        self._opacity.setOpacity(0.4 if dimmed else 1.0)


class LabelListWidget(QWidget):
    """Widget for managing annotation labels, with per-layer instance rows."""
    
    labelSelected = Signal(str)
    labelVisibilityChanged = Signal(str, bool)
    labelColorChanged = Signal(str, str)
    selectShapesRequested = Signal(str)
    deleteShapesRequested = Signal(str)
    removeLabelRequested = Signal(str)
    renameLabelRequested = Signal(str)
    labelsChanged = Signal()
    instanceClicked = Signal(int)        # canvas shape index
    instanceDeleteRequested = Signal(int)  # canvas shape index
    instanceRenameRequested = Signal(int)
    instanceDuplicateRequested = Signal(int)
    instanceCopyRequested = Signal(int)
    instanceConvertRequested = Signal(int, str)   # index, target shape type
    instanceReorderRequested = Signal(int, str)   # index, "front" | "back"
    obbRotateRequested = Signal(str, int)         # label, +90 / -90
    filterDuplicatesRequested = Signal(str)       # label: show ≥2 of it
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.labels: Dict[str, Dict] = {}  # label -> {color, visible, count}
        self._color_memory: Dict[str, str] = {}  # survives removal (undo, rename)
        self.instances: Dict[str, List[Tuple[int, str]]] = {}  # label -> (index, shape_type)
        self._loading = False
        self.setupUI()
    
    def setupUI(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        
        # Header
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        
        header_layout.addWidget(QLabel("Labels"))
        header_layout.addStretch()
        
        self.add_label_btn = QPushButton("+ Add Label")
        # clicked(bool) would otherwise pass its checked flag as the label.
        self.add_label_btn.clicked.connect(lambda checked=False: self.addLabel())
        header_layout.addWidget(self.add_label_btn)
        
        layout.addWidget(header)
        
        # Label tree (top-level = label, children = overlapping instances)
        self.list_widget = QTreeWidget()
        self.list_widget.setHeaderHidden(True)
        self.list_widget.setRootIsDecorated(True)
        self.list_widget.setAlternatingRowColors(True)
        self.list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self._onContextMenu)
        self.list_widget.itemClicked.connect(self.onItemClicked)
        layout.addWidget(self.list_widget, 1)
    
    def addLabel(
        self, label: str = None, color: str = None, visible: bool = True
    ):
        """Add a new label to the list."""
        # Defensive: some Qt signals pass a bool as the first argument.
        if label is not None and not isinstance(label, str):
            label = None
        if label is None:
            label, ok = QInputDialog.getText(self, "New Label", "Label name:")
            if not ok:
                return None
            label = label.strip()
        else:
            label = label.strip()
        if not label:
            return None
        
        if label in self.labels:
            return label
        
        if color is None:
            # A label that comes back after a rename or undo keeps its color.
            color = self._color_memory.get(label) or ANNOTATION_COLORS[
                len(self.labels) % len(ANNOTATION_COLORS)
            ]
        self._color_memory[label] = color
        
        self.labels[label] = {
            'color': color,
            'visible': bool(visible),
            'count': 0
        }
        
        self._addLabelToList(label, color, bool(visible))
        if not self._loading:
            self.labelsChanged.emit()
        return label
    
    def _addLabelToList(self, label: str, color: str, visible: bool):
        """Add label widget to the tree."""
        label = str(label)
        item = QTreeWidgetItem()
        item.setData(0, Qt.UserRole, label)
        item.setToolTip(0, label)
        
        widget = LabelItemWidget(label, color, visible)
        widget.setCount(0)
        widget.visibilityChanged.connect(self._onLabelVisibilityChanged)
        widget.colorChanged.connect(self._onLabelColorChanged)
        widget.contextMenuRequested.connect(self.showLabelMenu)
        widget.obbRotateRequested.connect(self.obbRotateRequested)
        
        self.list_widget.addTopLevelItem(item)
        self.list_widget.setItemWidget(item, 0, widget)
    
    def _onLabelColorChanged(self, label: str, color: str):
        if label in self.labels:
            self.labels[label]['color'] = color
        self._color_memory[label] = color
        self.labelColorChanged.emit(label, color)
        if not self._loading:
            self.labelsChanged.emit()

    def _onLabelVisibilityChanged(self, label: str, visible: bool):
        if label in self.labels:
            self.labels[label]['visible'] = bool(visible)
        self.labelVisibilityChanged.emit(label, visible)
        if not self._loading:
            self.labelsChanged.emit()

    def setLabels(self, labels: List[dict]):
        """Bulk load persisted label metadata."""
        self._loading = True
        try:
            self.clear()
            for data in labels or []:
                name = (data.get('name') or '').strip()
                if not name:
                    continue
                self.addLabel(
                    name,
                    color=data.get('color'),
                    visible=data.get('visible', True),
                )
        finally:
            self._loading = False

    def getLabelState(self) -> List[dict]:
        """Return label metadata for persistence."""
        return [
            {
                'name': label,
                'color': data.get('color', ''),
                'visible': bool(data.get('visible', True)),
            }
            for label, data in self.labels.items()
        ]

    def renameLabel(self, old: str, new: str) -> Optional[str]:
        """Rename or merge a label; returns the resulting label color."""
        if old not in self.labels or old == new:
            return self.labels.get(old, {}).get('color')

        old_data = self.labels.pop(old)
        if new in self.labels:
            color = self.labels[new].get('color', old_data.get('color', ''))
            self._color_memory[old] = old_data.get('color', '')
            self._removeRow(old)
            if not self._loading:
                self.labelsChanged.emit()
            return color

        self.labels[new] = old_data
        self._color_memory[new] = old_data.get('color', '')
        item = self._findItem(old)
        if item is not None:
            item.setData(0, Qt.UserRole, new)
            item.setToolTip(0, new)
            widget = self.list_widget.itemWidget(item, 0)
            if widget is not None:
                widget.label = new
                widget.label_text.setText(new)
                widget.label_text.setToolTip(new)
        if not self._loading:
            self.labelsChanged.emit()
        return old_data.get('color', '')
    
    def syncFromShapes(self, shapes: List[dict]):
        """Add labels found in shapes, refresh counts, and rebuild instance rows.

        ``shapes`` is the current image's shape list in z-order (index 0 is the
        bottom layer, the last is the top), so the per-label child rows can be
        ordered by layer.
        """
        counts: Dict[str, int] = {}
        instances: Dict[str, List[Tuple[int, str]]] = {}
        for index, shape in enumerate(shapes or []):
            label = shape.get('label') or ''
            if not label:
                continue
            counts[label] = counts.get(label, 0) + 1
            if label not in self.labels:
                self.addLabel(label)
            instances.setdefault(label, []).append(
                (index, shape.get('shape_type') or 'polygon')
            )
        
        self.instances = instances
        for label in self.labels:
            self.setLabelCount(label, counts.get(label, 0))
            self._setInstances(label, instances.get(label, []))
    
    def _setInstances(self, label: str, entries: List[Tuple[int, str]]):
        """Rebuild the child rows for a label, top layer first."""
        item = self._findItem(label)
        if item is None:
            return
        was_expanded = item.isExpanded()
        item.takeChildren()
        for pos, (index, shape_type) in enumerate(reversed(entries), start=1):
            text = f"Layer 1 (top) · {shape_type}" if pos == 1 else f"Layer {pos} · {shape_type}"
            child = QTreeWidgetItem([text])
            child.setData(0, Qt.UserRole, index)
            child.setData(0, Qt.UserRole + 1, shape_type)
            child.setToolTip(0, text)
            item.addChild(child)
        item.setExpanded(was_expanded)
        # The arrow controls only make sense where oriented boxes exist.
        widget = self.list_widget.itemWidget(item, 0)
        if widget is not None:
            widget.setObbControlsVisible(
                any(kind == "oriented_rectangle" for _, kind in entries)
            )
    
    def setSelectedLabels(self, labels: List[str]):
        """Highlight the top-level rows for the given labels."""
        labels = set(labels or [])
        self.list_widget.clearSelection()
        for i in range(self.list_widget.topLevelItemCount()):
            item = self.list_widget.topLevelItem(i)
            if item and item.data(0, Qt.UserRole) in labels:
                item.setSelected(True)
    
    def getLabels(self) -> List[str]:
        """Return all known label names."""
        return list(self.labels.keys())
    
    def getLabelColors(self) -> Dict[str, str]:
        """Return a label -> color mapping for the canvas."""
        return {label: data.get('color', '') for label, data in self.labels.items()}
    
    def labelColor(self, label: str) -> str:
        """Return the configured color for a label."""
        return self.labels.get(label, {}).get('color', '')
    
    def currentLabel(self) -> str:
        """Return the currently highlighted label, if any."""
        for item in self.list_widget.selectedItems():
            if item.parent() is None:
                return item.data(0, Qt.UserRole) or ""
        return ""
    
    def setLabelCount(self, label: str, count: int):
        """Update shape count for label."""
        if label not in self.labels:
            return
        self.labels[label]['count'] = count
        item = self._findItem(label)
        widget = self.list_widget.itemWidget(item, 0) if item else None
        if widget is not None:
            widget.setCount(count)
    
    def refreshIcons(self):
        """Re-tint every label row after the theme changed."""
        for index in range(self.list_widget.topLevelItemCount()):
            item = self.list_widget.topLevelItem(index)
            widget = self.list_widget.itemWidget(item, 0)
            if widget is not None and hasattr(widget, "refreshTheme"):
                widget.refreshTheme()

    def setLabelVisibility(self, label: str, visible: bool):
        """Reflect an externally applied visibility state in the row UI."""
        if label not in self.labels:
            return
        self.labels[label]['visible'] = bool(visible)

        item = self._findItem(label)
        widget = self.list_widget.itemWidget(item, 0) if item else None
        if widget is not None:
            blocker = QSignalBlocker(widget.visible_cb)
            widget.visible_cb.setChecked(bool(visible))
            del blocker
            widget.visible = bool(visible)
            widget._updateVisibilityIcon()
    
    def onItemClicked(self, item: QTreeWidgetItem, column: int):
        """Handle a click on a label row or an instance row."""
        if item is None:
            return
        if item.parent() is not None:
            index = item.data(0, Qt.UserRole)
            if isinstance(index, int):
                self.instanceClicked.emit(index)
            return
        widget = self.list_widget.itemWidget(item, 0)
        if widget is not None:
            self.labelSelected.emit(widget.label)

    def _onContextMenu(self, pos):
        """Route a right-click to the label menu or an instance menu."""
        item = self.list_widget.itemAt(pos)
        if item is None:
            return
        global_pos = self.list_widget.viewport().mapToGlobal(pos)
        if item.parent() is not None:
            index = item.data(0, Qt.UserRole)
            if isinstance(index, int):
                shape_type = item.data(0, Qt.UserRole + 1)
                self._showInstanceMenu(index, global_pos, shape_type)
            return
        label = item.data(0, Qt.UserRole)
        if label:
            self.showLabelMenu(label, global_pos)

    #: Shape types the layer menu can convert a shape to, with display names.
    CONVERTIBLE_TO = (
        ("rectangle", "Bounding Box"),
        ("polygon", "Polygon"),
    )

    def _buildInstanceMenu(
        self, index: int, shape_type: Optional[str] = None
    ) -> QMenu:
        """Build the context menu for one layer row.

        Split from :meth:`_showInstanceMenu` so tests can inspect it without
        blocking on a modal popup.
        """
        shape_type = (shape_type or "").lower()
        menu = QMenu(self)
        menu.setToolTipsVisible(True)

        actions = {}
        actions["select"] = menu.addAction("Select Shape")
        actions["rename"] = menu.addAction("Rename Shape Label…")
        menu.addSeparator()
        actions["duplicate"] = menu.addAction("Duplicate Shape")
        actions["copy"] = menu.addAction("Copy Shape")

        convert_menu = menu.addMenu("Convert To")
        for target, text in self.CONVERTIBLE_TO:
            action = convert_menu.addAction(text)
            # Converting a shape to the type it already is would be a no-op.
            action.setEnabled(bool(shape_type) and shape_type != target)
            actions[f"convert:{target}"] = action

        menu.addSeparator()
        actions["front"] = menu.addAction("Move to Front")
        actions["back"] = menu.addAction("Move to Back")
        actions["delete"] = menu.addAction("Delete Shape")
        for key, action in actions.items():
            action.setData(key)
        menu.setProperty("ae_actions", actions)
        return menu

    def _showInstanceMenu(
        self, index: int, global_pos: QPoint, shape_type: Optional[str] = None
    ):
        """Context menu for a single shape instance (a layer of a label)."""
        menu = self._buildInstanceMenu(index, shape_type)
        chosen = menu.exec(global_pos)
        if chosen is not None:
            self._handleInstanceAction(index, chosen.data())

    def _handleInstanceAction(self, index: int, key: str):
        """Route one layer-menu entry to its signal."""
        if not key:
            return
        if key == "select":
            self.instanceClicked.emit(index)
        elif key == "rename":
            self.instanceRenameRequested.emit(index)
        elif key == "duplicate":
            self.instanceDuplicateRequested.emit(index)
        elif key == "copy":
            self.instanceCopyRequested.emit(index)
        elif key == "delete":
            self.instanceDeleteRequested.emit(index)
        elif key == "front":
            self.instanceReorderRequested.emit(index, "front")
        elif key == "back":
            self.instanceReorderRequested.emit(index, "back")
        elif key.startswith("convert:"):
            self.instanceConvertRequested.emit(index, key.split(":", 1)[1])

    def showLabelMenu(self, label: str, global_pos: QPoint):
        """Show the label context menu at a global position."""
        if not label:
            return
        menu = QMenu(self)
        select_action = menu.addAction("Select Shapes")
        delete_action = menu.addAction("Delete Shapes")
        menu.addSeparator()
        rotate_cw = rotate_ccw = None
        if self.labelHasOrientedBoxes(label):
            rotate_cw = menu.addAction("Turn Box Arrow Clockwise 90°")
            rotate_ccw = menu.addAction("Turn Box Arrow Anticlockwise 90°")
            menu.addSeparator()
        rename_action = menu.addAction("Rename Label...")
        filter_dupes = menu.addAction("Filter Images with ≥2 of This Label")
        remove_action = menu.addAction("Remove Label")

        chosen = menu.exec(global_pos)
        if chosen is select_action:
            self.selectShapesRequested.emit(label)
        elif chosen is delete_action:
            self.deleteShapesRequested.emit(label)
        elif rotate_cw is not None and chosen is rotate_cw:
            self.obbRotateRequested.emit(label, 90)
        elif rotate_ccw is not None and chosen is rotate_ccw:
            self.obbRotateRequested.emit(label, -90)
        elif chosen is rename_action:
            self.renameLabelRequested.emit(label)
        elif chosen is filter_dupes:
            self.filterDuplicatesRequested.emit(label)
        elif chosen is remove_action:
            self.removeLabelRequested.emit(label)

    def labelHasOrientedBoxes(self, label: str) -> bool:
        """Whether this label has oriented boxes on the current image."""
        return any(
            kind == "oriented_rectangle"
            for _, kind in self.instances.get(label, [])
        )

    def labelCount(self, label: str) -> int:
        """Return the recorded shape count for a label."""
        return int(self.labels.get(label, {}).get('count', 0))

    def _findItem(self, label: str) -> Optional[QTreeWidgetItem]:
        for i in range(self.list_widget.topLevelItemCount()):
            item = self.list_widget.topLevelItem(i)
            if item and item.data(0, Qt.UserRole) == label:
                return item
        return None

    def _removeRow(self, label: str) -> None:
        for i in range(self.list_widget.topLevelItemCount() - 1, -1, -1):
            item = self.list_widget.topLevelItem(i)
            if item and item.data(0, Qt.UserRole) == label:
                self.list_widget.takeTopLevelItem(i)

    def removeLabel(self, label: str) -> bool:
        """Remove a label row and its stored metadata."""
        if label not in self.labels:
            return False
        del self.labels[label]
        self._removeRow(label)
        if not self._loading:
            self.labelsChanged.emit()
        return True
    
    def clear(self):
        """Clear all labels (and the remembered colors of another project)."""
        self.labels.clear()
        self._color_memory.clear()
        self.instances.clear()
        self.list_widget.clear()
