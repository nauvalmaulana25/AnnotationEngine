"""Shared pieces of the Auto Annotate dialog: constants and the reference list."""

from typing import List, Optional
from PySide6.QtWidgets import (
    QPushButton, QWidget, QFrame, QScrollArea, QListWidget, QListWidgetItem,
    QAbstractItemView, QStyle, QStyleOptionViewItem,
)
from PySide6.QtCore import Qt, QSettings, Signal
from annotation_engine.services.keypoint_references import reference_summary

# Box sources offered on the MobileSAM tab.
BOX_SOURCE_EXISTING = "existing"
BOX_SOURCE_SELECTED = "selected"
BOX_SOURCE_ALL = "all"

# Image scope offered on the YOLO tab.
YOLO_SCOPE_CURRENT = "current"
YOLO_SCOPE_SELECTED = "selected"
YOLO_SCOPE_ALL = "all"
YOLO_SCOPE_UNANNOTATED = "unannotated"

# YOLO-E can return masks (its strength) or plain boxes.
YOLOE_OUTPUT_POLYGON = "polygon"
YOLOE_OUTPUT_RECTANGLE = "rectangle"

# Height cap for the label checklist; projects can have many labels.
LABEL_LIST_MAX_HEIGHT = 130

# Bounds for the reference picker.  A row is ~48 px once the QSS item padding
# and margin are applied, so 150 px keeps three rows visible before the list
# scrolls.  Without a floor the list was the only flexible widget in the form
# and absorbed the whole height shortfall, collapsing to a single row.
REFERENCE_LIST_MIN_HEIGHT = 150
REFERENCE_LIST_MAX_HEIGHT = 290

# Settings key holding the last chosen inference device.
DEVICE_SETTING_KEY = "auto_annotate/device"
# Last chosen performance preset for Grounding DINO ("standard" / "low_spec").
GROUNDING_DINO_PERFORMANCE_KEY = "auto_annotate/grounding_dino_performance"
# Last chosen performance preset for YOLO ("standard" / "low_spec").
YOLO_PERFORMANCE_KEY = "auto_annotate/yolo_performance"
# Last chosen image scope for the keypoint tab.
KEYPOINT_SCOPE_SETTING_KEY = "auto_annotate/keypoint_scope"
# Ticked reference images, per project, for the keypoint and YOLO-E tabs.
KEYPOINT_REFERENCES_SETTING_KEY = "auto_annotate/keypoint_references/{project_id}"
YOLOE_REFERENCES_SETTING_KEY = "auto_annotate/yoloe_references/{project_id}"
# Whether mirrored keypoint labels (left_eye/right_eye) are assigned by side.
KEYPOINT_PAIRS_SETTING_KEY = "auto_annotate/keypoint_pairs/{project_id}"

def reference_label(candidate: dict) -> str:
    """Row text for a reference image: name plus readiness."""
    name = candidate.get("filename") or str(candidate.get("image_id"))
    return f"{name} — {reference_summary(candidate)}"


def reference_filter_button(text: str, slot) -> QPushButton:
    """A bulk-select button sized to its own label.

    These were capped at 64 px, but ``QPushButton`` adds 16 px of padding on
    each side plus a 1 px border, so the cap clipped the wider labels
    ("Objects", "Points", "Ready") at both ends: the button centres its text
    and paints the overflow off either edge.
    """
    button = QPushButton(text)
    button.clicked.connect(slot)
    return button


def scrollable_page(page: QWidget) -> QScrollArea:
    """Wrap a tall form page so it scrolls instead of dictating the height.

    A tab full of fixed-height controls otherwise sets the dialog's minimum
    height above the screen, and the flexible widgets inside it — the
    reference list — absorb the whole shortfall and collapse to one row.
    """
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setWidget(page)
    return scroll


def load_reference_ids(key: str) -> List[int]:
    """Read a comma-separated image-id list from ``QSettings``."""
    if not key:
        return []
    raw = QSettings().value(key, "")
    if raw in (None, ""):
        return []
    values = raw if isinstance(raw, (list, tuple)) else str(raw).split(",")
    image_ids = []
    for value in values:
        try:
            image_ids.append(int(str(value).strip()))
        except (TypeError, ValueError):
            continue
    return image_ids


def store_reference_ids(key: str, image_ids: List[int]) -> None:
    """Persist the ticked reference ids for the next dialog open."""
    if not key:
        return
    QSettings().setValue(key, ",".join(str(int(i)) for i in image_ids))


class ReferenceListWidget(QListWidget):
    """Checkable list of reference images shared by the YOLO-E and keypoint tabs.

    The checkbox decides whether an image feeds the model, while the current
    row decides which image "Annotate…" opens.  Keeping the two separate is
    what makes few-shot usable: several images can be ticked, but only one is
    highlighted for editing.
    """

    checkedChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._candidates = {}
        self.setMinimumWidth(320)
        self.setMinimumHeight(REFERENCE_LIST_MIN_HEIGHT)
        self.setMaximumHeight(REFERENCE_LIST_MAX_HEIGHT)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setToolTip(
            "Tick every image to use as a reference. Click a row to highlight "
            "it for Annotate…"
        )
        self.itemChanged.connect(self._onItemChanged)

    def _onItemChanged(self, _item):
        self.checkedChanged.emit()

    def mouseReleaseEvent(self, event):
        """Toggle a row's checkbox when the click misses the tiny indicator."""
        item = self.itemAt(event.position().toPoint())
        if item is not None:
            option = QStyleOptionViewItem()
            option.initFrom(self)
            option.rect = self.visualItemRect(item)
            option.features |= (
                QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
            )
            indicator = self.style().subElementRect(
                QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, self
            )
            if not indicator.contains(event.position().toPoint()):
                item.setCheckState(
                    Qt.CheckState.Unchecked
                    if item.checkState() == Qt.CheckState.Checked
                    else Qt.CheckState.Checked
                )
        super().mouseReleaseEvent(event)

    def setCandidates(self, candidates, checked_ids=None):
        """Rebuild the list; keep the previous ticks unless told otherwise."""
        previous = self.checkedIds()
        wanted = set(previous if checked_ids is None else checked_ids)
        self._candidates = {
            int(candidate["image_id"]): candidate
            for candidate in (candidates or [])
        }
        self.blockSignals(True)
        self.clear()
        for candidate in candidates or []:
            image_id = int(candidate["image_id"])
            item = QListWidgetItem(reference_label(candidate))
            item.setData(Qt.UserRole, image_id)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(
                Qt.Checked if image_id in wanted else Qt.Unchecked
            )
            self.addItem(item)
        self.blockSignals(False)
        self.checkedChanged.emit()

    def checkedIds(self) -> List[int]:
        return [
            int(self.item(index).data(Qt.UserRole))
            for index in range(self.count())
            if self.item(index).checkState() == Qt.Checked
        ]

    def checkedCandidates(self) -> List[dict]:
        return [
            self._candidates[image_id]
            for image_id in self.checkedIds()
            if image_id in self._candidates
        ]

    def currentCandidate(self) -> Optional[dict]:
        item = self.currentItem()
        if item is None:
            return None
        return self._candidates.get(int(item.data(Qt.UserRole)))

    def setCheckedIds(self, image_ids, emit: bool = True) -> None:
        wanted = {int(image_id) for image_id in image_ids}
        self.blockSignals(True)
        for index in range(self.count()):
            item = self.item(index)
            item.setCheckState(
                Qt.Checked
                if int(item.data(Qt.UserRole)) in wanted
                else Qt.Unchecked
            )
        self.blockSignals(False)
        if emit:
            self.checkedChanged.emit()

    def checkAll(self, predicate=None) -> None:
        """Tick every row, or every row satisfying ``predicate``."""
        self.blockSignals(True)
        for index in range(self.count()):
            item = self.item(index)
            candidate = self._candidates.get(int(item.data(Qt.UserRole)))
            if predicate is not None and not (
                candidate and predicate(candidate)
            ):
                continue
            item.setCheckState(Qt.Checked)
        self.blockSignals(False)
        self.checkedChanged.emit()

    def clearChecks(self) -> None:
        self.setCheckedIds([])

    def selectFirstChecked(self) -> None:
        """Highlight the first ticked row so Annotate… has a target."""
        for index in range(self.count()):
            item = self.item(index)
            if item.checkState() == Qt.Checked:
                self.setCurrentItem(item)
                self.scrollToItem(item)
                return
        if self.count() and self.currentItem() is None:
            self.setCurrentRow(0)
