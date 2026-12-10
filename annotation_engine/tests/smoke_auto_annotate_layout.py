"""Headless smoke test for the Auto Annotate reference picker layout.

Two regressions this pins down, both reported from the Keypoints tab in
YOLO-E text-prompt mode:

1. Only one reference row was visible.  ``ReferenceListWidget`` was capped at
   110 px while a row is ~48 px, and it had no minimum height, so it was the
   only flexible widget in the form and absorbed the entire height shortfall.
   The tab was also taller than the screen, which forced the dialog to its
   minimum size and left no surplus for the list.

2. The "All" / "Objects" / "Points" / "None" buttons were capped at 64 px.
   ``QPushButton`` adds 16 px of padding per side plus a 1 px border, so the
   wider labels needed 84 / 75 / 70 px and were clipped at both ends.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea
from PySide6.QtGui import QFontMetrics

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


from annotation_engine.ui.styles import get_application_stylesheet
app.setStyleSheet(get_application_stylesheet(False))

from annotation_engine.ui.dialogs import auto_annotate as aa


def candidate(index):
    return {
        "image_id": index,
        "image_path": f"/tmp/project/images/frame_{index:04d}.jpg",
        "filename": f"frame_{index:04d}.jpg",
        "width": 1920,
        "height": 1080,
        "objects": [
            {
                "label": "eye",
                "shape": {"shape_type": "rectangle", "label": "eye"},
                "bbox": [10, 10, 110, 110],
                "polygon": [[10, 10], [110, 10], [110, 110], [10, 110]],
                "keypoints": [{"label": "pupil", "x": 50, "y": 50}],
            }
        ],
        "orphan_keypoints": [],
        "state": "ready",
    }


CANDIDATES = [candidate(i) for i in range(1, 13)]

dialog = aa.AutoAnnotateDialog(
    None, 1, [], labels=["eye"],
    reference_candidates=CANDIDATES, initial_tab="Keypoints",
)
dialog.show()
for _ in range(6):
    app.processEvents()

keypoints_index = [
    dialog.tabs.tabText(i) for i in range(dialog.tabs.count())
].index("Keypoints")
dialog.tabs.setCurrentIndex(keypoints_index)
for _ in range(6):
    app.processEvents()

# ------------------------------------------------------- list has a real floor
keypoint_list = dialog.keypoint_reference_list
row_height = keypoint_list.sizeHintForRow(0)
check("a reference row is taller than 40 px", row_height > 40, row_height)
check("the list can never shrink to a single row",
      keypoint_list.minimumHeight() >= row_height * 3,
      (keypoint_list.minimumHeight(), row_height))
check("the list shows at least three rows",
      keypoint_list.viewport().height() >= row_height * 3,
      (keypoint_list.viewport().height(), row_height))
check("the list still caps its height",
      keypoint_list.maximumHeight() >= row_height * 6,
      keypoint_list.maximumHeight())
check("the list never grows past its cap",
      keypoint_list.height() <= keypoint_list.maximumHeight(),
      (keypoint_list.height(), keypoint_list.maximumHeight()))
check("twelve references make the list scroll",
      keypoint_list.verticalScrollBar().maximum() > 0,
      keypoint_list.verticalScrollBar().maximum())

# ------------------------------------------------ bulk buttons are not clipped
def audit_buttons(row_widget, tag):
    metrics = QFontMetrics(dialog.keypoint_annotate_btn.font())
    clipped = []
    for button in row_widget.findChildren(QPushButton):
        # QSS: padding 8px 16px + 1px border each side.
        needed = metrics.horizontalAdvance(button.text()) + 34
        if button.width() < needed:
            clipped.append((button.text(), button.width(), needed))
    check(f"[{tag}] every bulk button fits its label", not clipped, clipped)
    return clipped


audit_buttons(dialog.keypoint_reference_row, "Keypoints")

# ---------------------------------------------------- keypoints tab scrolls
check("the keypoints tab is a scroll area",
      isinstance(dialog.keypoints_tab, QScrollArea),
      type(dialog.keypoints_tab).__name__)
check("the scroll area holds the original form page",
      dialog.keypoints_tab.widget() is dialog.keypoints_page)
check("the form page is still reachable by name",
      dialog.keypoints_page is not None
      and dialog.keypoints_page.layout() is not None)
check("opening on the keypoints tab selects it",
      dialog.tabs.currentWidget() is dialog.keypoints_tab)

# --------------------------------------------- the dialog fits on a laptop
check("the dialog honours its intended 800x680 size",
      dialog.height() <= 700, dialog.size().toTuple())
check("the dialog minimum height fits a 768 px screen",
      dialog.minimumSizeHint().height() <= 740,
      dialog.minimumSizeHint().toTuple())
check("the tall form scrolls instead of stretching the dialog",
      dialog.keypoints_tab.verticalScrollBar().maximum() > 0,
      dialog.keypoints_tab.verticalScrollBar().maximum())


def scrollbar_handle_pixels(scroll_area):
    """Count painted pixels in the scrollbar column of a scroll area."""
    bar = scroll_area.verticalScrollBar()
    if not bar.isVisible():
        return 0
    image = scroll_area.grab().toImage()
    background = image.pixelColor(0, 0).name()
    right = image.width()
    return sum(
        1
        for x in range(right - bar.width(), right)
        for y in range(0, image.height(), 3)
        if image.pixelColor(x, y).name() != background
    )


# The QSS used to inset the handle by 4 px inside an 8 px track, leaving a
# zero-width handle: every scrollbar in the app was invisible.  A scrollable
# tab is unusable if its scrollbar cannot be seen, so this is checked here.
check("the tab's scrollbar handle is actually painted",
      scrollbar_handle_pixels(dialog.keypoints_tab) > 0,
      scrollbar_handle_pixels(dialog.keypoints_tab))
check("the reference list's scrollbar handle is painted",
      scrollbar_handle_pixels(dialog.keypoint_reference_list) > 0,
      scrollbar_handle_pixels(dialog.keypoint_reference_list))

# the list keeps three rows even at the minimum dialog size
dialog.resize(dialog.minimumSizeHint())
for _ in range(6):
    app.processEvents()
check("the list keeps three rows at the minimum dialog size",
      dialog.keypoint_reference_list.viewport().height() >= row_height * 3,
      (dialog.keypoint_reference_list.viewport().height(), row_height))

# and it grows when the tab itself has room (YOLO-E is not scrollable, so the
# list absorbs the surplus there; the keypoints page keeps a stable four rows)
dialog.resize(900, 1100)
for _ in range(6):
    app.processEvents()
check("a taller dialog never pushes the list past its cap",
      dialog.keypoint_reference_list.height()
      <= dialog.keypoint_reference_list.maximumHeight(),
      (dialog.keypoint_reference_list.height(),
       dialog.keypoint_reference_list.maximumHeight()))

# ------------------------------------------------------ YOLO-E tab is fixed too
dialog.resize(800, 680)
dialog.tabs.setCurrentIndex(
    [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())].index("YOLO-E")
)
dialog.yoloe_prompt_mode.setCurrentIndex(
    dialog.yoloe_prompt_mode.findData("visual")
)
for _ in range(8):
    app.processEvents()

check("the YOLO-E list shares the three-row floor",
      dialog.yoloe_reference_list.viewport().height() >= row_height * 3,
      (dialog.yoloe_reference_list.viewport().height(), row_height))
audit_buttons(dialog.yoloe_reference_row, "YOLO-E")
check("the YOLO-E tab scrolls too",
      isinstance(dialog.yoloe_tab, QScrollArea)
      and dialog.yoloe_tab.widget() is dialog.yoloe_page,
      type(dialog.yoloe_tab).__name__)
check("visual-reference mode keeps the dialog on screen",
      dialog.minimumSizeHint().height() <= 740,
      dialog.minimumSizeHint().toTuple())
check("the YOLO-E tab's scrollbar handle is painted",
      scrollbar_handle_pixels(dialog.yoloe_tab) > 0,
      scrollbar_handle_pixels(dialog.yoloe_tab))

# --------------------------------------------------------- bulk select works
dialog.keypoint_reference_list.clearChecks()
dialog.keypoint_reference_list.checkAll()
check("All ticks every reference",
      len(dialog.keypoint_reference_list.checkedIds()) == len(CANDIDATES),
      len(dialog.keypoint_reference_list.checkedIds()))
dialog.keypoint_reference_list.clearChecks()
check("None unticks every reference",
      dialog.keypoint_reference_list.checkedIds() == [])

# --------------------------------------------------------------- teardown
dialog.close()

print()
if failures:
    print(f"FINAL_AA_LAYOUT_FAILED: {failures}")
    sys.exit(1)
print("FINAL_AA_LAYOUT_OK")
