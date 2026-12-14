"""Headless smoke test for UI: index search, list view, title bar, dimming."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_ui_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
config.THUMBNAIL_CACHE_DIR = TMP / "thumbs"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtCore import Qt, QModelIndex, QSize, QEvent, QPointF
from PySide6.QtGui import QPixmap, QColor, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QAbstractItemView

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


# ------------------------------------------------------------ search by index
from annotation_engine.ui.widgets.image_grid import (
    ImageGridModel, ImageFilterProxyModel,
)

images = [
    {"id": 10, "project_id": 1, "filename": "IMG_0010.jpg", "relative_path": "images/IMG_0010.jpg", "split": "train"},
    {"id": 11, "project_id": 1, "filename": "IMG_0011.jpg", "relative_path": "images/IMG_0011.jpg", "split": "val"},
    {"id": 12, "project_id": 1, "filename": "photo.jpg", "relative_path": "images/photo.jpg", "split": "train"},
]
model = ImageGridModel(images)
proxy = ImageFilterProxyModel()
proxy.setSourceModel(model)

proxy.setSearch("")
check("no filter shows all", proxy.rowCount() == 3, proxy.rowCount())

proxy.setSearch("photo")
check("filename filter matches", proxy.rowCount() == 1, proxy.rowCount())

proxy.setSearch("2")
check("index filter matches row 2 only", proxy.rowCount() == 1, proxy.rowCount())
matched = proxy.mapToSource(proxy.index(0, 0)).row()
check("index 2 maps to source row 1", matched == 1, matched)

proxy.setSearch("")
proxy.setSplit("val")
check("split filter keeps val only", proxy.rowCount() == 1, proxy.rowCount())

proxy.setSplit("All")
proxy.setSearch("999")
check("unmatched search shows none", proxy.rowCount() == 0, proxy.rowCount())

# Index role exposed by the model (used by the list delegate).
idx = model.index(1, 0)
check("model exposes 1-based index", model.data(idx, Qt.UserRole + 1) == 2,
      model.data(idx, Qt.UserRole + 1))


# --------------------------------------------------------------- list view
from annotation_engine.ui.widgets.image_grid import ImageGridWidget

grid = ImageGridWidget()
grid.setImages(images)
grid.setViewMode("list")
check("list mode active", grid.view_mode == "list")
check("list uses compact delegate",
      isinstance(grid.list_view.itemDelegate(), grid.list_delegate.__class__))
check("grid/list icons loaded",
      not grid.grid_btn.icon().isNull() and not grid.list_btn.icon().isNull())

grid.search_input.setText("2")
check("widget index search filters rows", grid.proxy_model.rowCount() == 1,
      grid.proxy_model.rowCount())


# ------------------------------------------- grid scroll regression (toggle)
grid.search_input.setText("")
grid.split_filter.setCurrentText("All")
grid.setViewMode("grid")
grid.resize(320, 520)
grid.show()
app.processEvents()

# A representative grid item height (ImageThumbnailDelegate sizeHint height).
sb = grid.list_view.verticalScrollBar()
initial_step = sb.singleStep()
check("grid initial singleStep is row-sized", initial_step > 1, initial_step)

# Toggle grid -> list -> grid and confirm the wheel step is preserved.
grid.setViewMode("list")
app.processEvents()
grid.setViewMode("grid")
app.processEvents()
restored_step = grid.list_view.verticalScrollBar().singleStep()
check("grid singleStep preserved after list round-trip",
      restored_step > 1, restored_step)
check("scroll mode is ScrollPerPixel",
      grid.list_view.verticalScrollMode()
      == QAbstractItemView.ScrollPerPixel)

# Index badge data is exposed by the grid model via Qt.UserRole + 1.
check("grid model exposes index badge value",
      grid.model.data(grid.model.index(0, 0), Qt.UserRole + 1) == 1)


# --------------------------------------------------------- label overlays
from annotation_engine.ui.colors import resolve_label_color

# Batch annotation loader roundtrip.
pid = dbm.create_project("Overlay", TMP / "projects")
b2 = Path(dbm.get_project(pid)["base_path"])
(b2 / "images").mkdir(parents=True, exist_ok=True)
ov_id = dbm.add_image(pid, "ov.png", "images/ov.png", 100, 100)
ov_pm = QPixmap(100, 100)
ov_pm.fill(QColor("white"))
ov_pm.save(str(b2 / "images" / "ov.png"))
dbm.save_annotation(ov_id, {
    "shapes": [
        {"label": "box", "shape_type": "rectangle",
         "points": [[10, 10], [50, 60]]},
        {"label": "hidden", "shape_type": "point", "points": [[5, 5]]},
    ],
    "imagePath": "ov.png",
})
annotations = dbm.get_project_annotations(pid)
check("batch annotations keyed by image id",
      annotations.get(ov_id) is not None
      and len(annotations[ov_id]) == 2, annotations)

# Overlay compositing in the model: with overlays off, base pixmap returned;
# with overlays on and shapes present, a distinct pixmap is produced.
ov_model = ImageGridModel([{
    "id": ov_id, "project_id": pid, "filename": "ov.png",
    "relative_path": "images/ov.png", "split": "train",
    "width": 100, "height": 100, "has_annotation": True,
}])
ov_model.setAnnotationData(
    annotations=annotations,
    label_colors={"box": "#ff0000", "hidden": "#00ff00"},
    label_visibility={"box": True, "hidden": False},
)

base_pm = ov_model.getThumbnail(ov_model.images[0])
check("overlay base thumbnail exists", base_pm is not None and not base_pm.isNull())

ov_model.setShowOverlays(True)
composed = ov_model.getOverlayThumbnail(ov_model.images[0])
check("overlay produces a pixmap", composed is not None and not composed.isNull())

# Rectangle regression: a rectangle (2 corner points) must fill a rectangular
# region, not collapse into a diagonal line. Sample two interior points that
# sit off the top-left -> bottom-right diagonal.
if composed is not None and not composed.isNull():
    img = composed.toImage()
    base_img = base_pm.toImage()
    sx = composed.width() / 100.0
    sy = composed.height() / 100.0
    changed = []
    for (ix, iy) in ((30, 20), (30, 40), (40, 30)):
        px = int(ix * sx)
        py = int(iy * sy)
        if (0 <= px < img.width() and 0 <= py < img.height()):
            c = img.pixelColor(px, py)
            b = base_img.pixelColor(px, py)
            changed.append(c != b)
    check("rectangle fills a 2D region (not a diagonal line)",
          all(changed) and len(changed) >= 3, changed)

# Hidden labels must be skipped: a point-only hidden shape leaves no mark, so
# the composed pixmap differs from base only because of the visible rectangle.
check("resolve_label_color returns configured color",
      resolve_label_color("box", {"box": "#ff0000"}).name() == "#ff0000")
check("resolve_label_color falls back to palette",
      resolve_label_color("zzz_unknown", {}).isValid())


# ----------------------------------------------------- annotation filters
from annotation_engine.ui.widgets.image_grid import (
    ImageFilterProxyModel, ImageGridModel, SHAPE_TYPE_FILTERS,
)

fimages = [
    {"id": 1, "project_id": 1, "filename": "a.jpg",
     "relative_path": "images/a.jpg", "split": "train"},
    {"id": 2, "project_id": 1, "filename": "b.jpg",
     "relative_path": "images/b.jpg", "split": "train"},
    {"id": 3, "project_id": 1, "filename": "c.jpg",
     "relative_path": "images/c.jpg", "split": "train"},
    {"id": 4, "project_id": 1, "filename": "d.jpg",
     "relative_path": "images/d.jpg", "split": "train"},
]
fmodel = ImageGridModel(fimages)
fmodel.setAnnotationData(annotations={
    1: [{"label": "box", "shape_type": "rectangle"},
        {"label": "box", "shape_type": "rectangle"}],   # duplicate 'box'
    2: [{"label": "car", "shape_type": "rectangle"}],   # has 'car'
    3: [],                                               # none
    4: [{"label": "box", "shape_type": "rectangle"},
        {"label": "person", "shape_type": "point"}],     # box + point
})
check("annotationState none", fmodel.annotationState(3) == "none")
check("annotationState has", fmodel.annotationState(2) == "has")
check("annotationState duplicate", fmodel.annotationState(1) == "duplicate")
check("labelCounts for duplicate image",
      fmodel.labelCounts(1) == {"box": 2}, fmodel.labelCounts(1))
check("shapeTypeCounts per image",
      fmodel.shapeTypeCounts(4) == {"rectangle": 1, "point": 1},
      fmodel.shapeTypeCounts(4))
check("countShapes by type alone",
      fmodel.countShapes(4, None, "point") == 1)
check("countShapes by label and type",
      fmodel.countShapes(4, "person", "point") == 1
      and fmodel.countShapes(4, "box", "point") == 0)
check("missing shape type is treated as polygon",
      fmodel.shapeType({"label": "untyped"}) == "polygon")

fproxy = ImageFilterProxyModel()
fproxy.setSourceModel(fmodel)

fproxy.setAnnotationFilter("none")
check("filter: no labels keeps only empty images", fproxy.rowCount() == 1)
fproxy.setAnnotationFilter("has")
check("filter: has labels excludes empty images", fproxy.rowCount() == 3)
fproxy.setAnnotationFilter("duplicate")
check("filter: duplicate labels keeps only dup images", fproxy.rowCount() == 1)

fproxy.setAnnotationFilter("has")
fproxy.setLabelFilter("box")
check("filter: has label 'box'", fproxy.rowCount() == 2, fproxy.rowCount())
fproxy.setAnnotationFilter("duplicate")
check("filter: duplicate label 'box'", fproxy.rowCount() == 1, fproxy.rowCount())
fproxy.setAnnotationFilter("all")
fproxy.setLabelFilter(None)
check("filter: all restores everything", fproxy.rowCount() == 4)

# Shape-type filter: stands alone, and narrows a chosen label.
fproxy.setAnnotationFilter("has")
fproxy.setShapeTypeFilter("point")
check("filter: shape type point", fproxy.rowCount() == 1,
      fproxy.rowCount())
fproxy.setLabelFilter("person")
check("filter: label with that shape type matches", fproxy.rowCount() == 1)
fproxy.setLabelFilter("box")
check("filter: label with the wrong shape type is excluded",
      fproxy.rowCount() == 0, fproxy.rowCount())
fproxy.setAnnotationFilter("duplicate")
check("filter: duplicate requires two matching shapes",
      fproxy.rowCount() == 0, fproxy.rowCount())
fproxy.setLabelFilter(None)
fproxy.setShapeTypeFilter("rectangle")
check("filter: duplicate shape type", fproxy.rowCount() == 1,
      fproxy.rowCount())
fproxy.setAnnotationFilter("all")
fproxy.setShapeTypeFilter(None)
check("filter: clearing the shape type restores everything",
      fproxy.rowCount() == 4)

# Duplicate threshold: the minimum instance count is user-adjustable.
tmodel = ImageGridModel([
    {"id": 11, "project_id": 1, "filename": "two.jpg"},
    {"id": 12, "project_id": 1, "filename": "three.jpg"},
    {"id": 13, "project_id": 1, "filename": "one.jpg"},
])
tmodel.setAnnotationData(annotations={
    11: [{"label": "box", "shape_type": "rectangle"}] * 2,
    12: [{"label": "box", "shape_type": "rectangle"}] * 3
        + [{"label": "person", "shape_type": "point"}] * 3,
    13: [{"label": "box", "shape_type": "rectangle"}],
})
tproxy = ImageFilterProxyModel()
tproxy.setSourceModel(tmodel)
check("duplicate threshold defaults to two",
      tproxy.duplicateThreshold() == 2)
tproxy.setAnnotationFilter("duplicate")
check("threshold 2 keeps two- and three-instance images",
      tproxy.rowCount() == 2, tproxy.rowCount())
tproxy.setDuplicateThreshold(3)
check("threshold 3 keeps only three-instance images",
      tproxy.rowCount() == 1, tproxy.rowCount())
tproxy.setDuplicateThreshold(1)
check("threshold clamps to a minimum of two",
      tproxy.duplicateThreshold() == 2 and tproxy.rowCount() == 2,
      (tproxy.duplicateThreshold(), tproxy.rowCount()))
tproxy.setDuplicateThreshold(3)
tproxy.setLabelFilter("person")
check("threshold applies to a chosen label",
      tproxy.rowCount() == 1, tproxy.rowCount())
tproxy.setLabelFilter("box")
tproxy.setShapeTypeFilter("point")
check("threshold applies to label plus shape type",
      tproxy.rowCount() == 0, tproxy.rowCount())
check("annotationState honours a raised threshold",
      tmodel.annotationState(11, 3) == "has"
      and tmodel.annotationState(12, 3) == "duplicate")
tproxy.setLabelFilter(None)
tproxy.setShapeTypeFilter(None)
tproxy.setDuplicateThreshold(2)

# Widget-level wiring: combos drive the proxy, label combo is populated + gated.
fw = ImageGridWidget()
fw.setImages(fimages)
fw.setAnnotationData(
    annotations={1: [{"label": "box", "shape_type": "rectangle"},
                     {"label": "box", "shape_type": "rectangle"}],
                 2: [{"label": "car", "shape_type": "point"}]},
    label_colors={"box": "#ff0000", "car": "#00ff00", "person": "#0000ff"},
    label_visibility={"box": True, "car": True, "person": True},
)
fw.show()
app.processEvents()
check("label filter lists project labels",
      [fw.label_filter.itemData(i) for i in range(fw.label_filter.count())]
      == [None, "box", "car", "person"],
      [fw.label_filter.itemData(i) for i in range(fw.label_filter.count())])
_count_texts = {
    fw.label_filter.itemData(i): fw.label_filter.itemText(i)
    for i in range(fw.label_filter.count())
}
check("label filter shows per-label image counts",
      _count_texts.get("box") == "box (1)"
      and _count_texts.get("car") == "car (1)"
      and _count_texts.get("person") == "person",
      _count_texts)
fw.annotation_filter.setCurrentIndex(fw.annotation_filter.findData("duplicate"))
check("duplicate filter enabled label combo", fw.label_filter.isEnabled())
check("widget duplicate filter matches", fw.proxy_model.rowCount() == 1)
check("duplicate threshold defaults to two",
      fw.duplicate_threshold.value() == 2
      and fw.duplicate_threshold.minimum() == 2,
      (fw.duplicate_threshold.value(), fw.duplicate_threshold.minimum()))
check("duplicate threshold enabled for duplicates",
      fw.duplicate_threshold.isEnabled())
fw.duplicate_threshold.setValue(3)
app.processEvents()
check("raising the threshold hides two-instance images",
      fw.proxy_model.rowCount() == 0, fw.proxy_model.rowCount())
check("the proxy receives the new threshold",
      fw.proxy_model.duplicateThreshold() == 3,
      fw.proxy_model.duplicateThreshold())
fw.duplicate_threshold.setValue(2)
app.processEvents()
check("lowering the threshold restores matches",
      fw.proxy_model.rowCount() == 1, fw.proxy_model.rowCount())
fw.applyLabelDuplicateFilter("box", 2)
check("duplicate quick filter selects the label",
      fw.annotation_filter.currentData() == "duplicate"
      and fw.label_filter.currentData() == "box"
      and fw.duplicate_threshold.value() == 2,
      (fw.annotation_filter.currentData(), fw.label_filter.currentData(),
       fw.duplicate_threshold.value()))
check("duplicate quick filter narrows to that label",
      fw.proxy_model.rowCount() == 1, fw.proxy_model.rowCount())
fw.annotation_filter.setCurrentIndex(fw.annotation_filter.findData("none"))
check("none filter disables label combo", not fw.label_filter.isEnabled())
check("none filter disables the duplicate threshold",
      not fw.duplicate_threshold.isEnabled())

# Shape-type combo mirrors the proxy and composes with the label.
check("shape filter lists the shape types",
      [fw.shape_filter.itemData(i) for i in range(fw.shape_filter.count())]
      == [value for _, value in SHAPE_TYPE_FILTERS],
      [fw.shape_filter.itemData(i) for i in range(fw.shape_filter.count())])
check("none filter disables the shape combo",
      not fw.shape_filter.isEnabled())
check("none filter resets the shape combo",
      fw.shape_filter.currentIndex() == 0)
fw.annotation_filter.setCurrentIndex(fw.annotation_filter.findData("all"))
check("all filter enables the shape combo", fw.shape_filter.isEnabled())
fw.shape_filter.setCurrentIndex(fw.shape_filter.findData("point"))
check("widget shape filter keeps images with points",
      fw.proxy_model.rowCount() == 1, fw.proxy_model.rowCount())
fw.annotation_filter.setCurrentIndex(fw.annotation_filter.findData("has"))
fw.label_filter.setCurrentIndex(fw.label_filter.findData("car"))
check("widget label+shape filter matches",
      fw.proxy_model.rowCount() == 1, fw.proxy_model.rowCount())
fw.label_filter.setCurrentIndex(fw.label_filter.findData("box"))
check("widget label+shape filter mismatch",
      fw.proxy_model.rowCount() == 0, fw.proxy_model.rowCount())
fw.annotation_filter.setCurrentIndex(fw.annotation_filter.findData("all"))
check("a disabled label combo stops filtering",
      fw.proxy_model.rowCount() == 1, fw.proxy_model.rowCount())
# A shape filter must not follow the user into another project.
fw.shape_filter.setCurrentIndex(fw.shape_filter.findData("point"))
fw.duplicate_threshold.setValue(4)
fw.setImages([{"id": 9, "project_id": 2, "filename": "z.jpg",
               "relative_path": "images/z.jpg", "split": "train"}])
check("shape filter resets when the project changes",
      fw.shape_filter.currentIndex() == 0, fw.shape_filter.currentIndex())
check("duplicate threshold resets when the project changes",
      fw.duplicate_threshold.value() == 2
      and fw.proxy_model.duplicateThreshold() == 2,
      (fw.duplicate_threshold.value(),
       fw.proxy_model.duplicateThreshold()))
fw.setImages(fimages)
fw.shape_filter.setCurrentIndex(fw.shape_filter.findData("point"))
fw.duplicate_threshold.setValue(4)
fw.setImages(fimages + [{"id": 5, "project_id": 1, "filename": "e.jpg",
                         "relative_path": "images/e.jpg", "split": "train"}])
check("shape filter survives a same-project refresh",
      fw.shape_filter.currentData() == "point",
      fw.shape_filter.currentData())
check("duplicate threshold survives a same-project refresh",
      fw.duplicate_threshold.value() == 4,
      fw.duplicate_threshold.value())
# Leave clean defaults for the selection tests below.
fw.setImages(fimages)
fw.shape_filter.setCurrentIndex(fw.shape_filter.findData(None))
fw.label_filter.setCurrentIndex(0)

# Grid selection must survive filter toggles (arrow-key navigation context).
def grid_current_image_id(widget):
    idx = widget.list_view.currentIndex()
    if idx.row() < 0:
        return None
    source = widget.proxy_model.mapToSource(idx)
    image = widget.model.getImage(source.row())
    return image['id'] if image else None

fw.annotation_filter.setCurrentIndex(fw.annotation_filter.findData("all"))
app.processEvents()
fw.revealImage(2)
app.processEvents()
check("grid selects the revealed image", grid_current_image_id(fw) == 2,
      grid_current_image_id(fw))
fw.annotation_filter.setCurrentIndex(fw.annotation_filter.findData("none"))
app.processEvents()
fw.annotation_filter.setCurrentIndex(fw.annotation_filter.findData("all"))
app.processEvents()
check("selection restored after switching filter back",
      grid_current_image_id(fw) == 2, grid_current_image_id(fw))


# --------------------------------------------------------------- title bar
import annotation_engine.ui.main_window as mw
import annotation_engine.ui.main_window_mixins.auto_annotate as mw_auto
mw.MainWindow.showWelcomeDialog = lambda self: None

project_id = dbm.create_project("UI Smoke", TMP / "projects")
base = Path(dbm.get_project(project_id)["base_path"])
(base / "images").mkdir(parents=True, exist_ok=True)
for name in ("a.png", "b.png"):
    pixmap = QPixmap(120, 90)
    pixmap.fill(QColor("white"))
    pixmap.save(str(base / "images" / name))
dbm.add_image(project_id, "a.png", "images/a.png", 120, 90)
dbm.add_image(project_id, "b.png", "images/b.png", 120, 90)
img_ids = [i["id"] for i in dbm.get_project_images(project_id)]

window = mw.MainWindow()
window.loadProject(project_id)
window.show()
app.processEvents()
window.loadImage(img_ids[0])
app.processEvents()

check("title shows 1/2", "1/2" in window.windowTitle(), window.windowTitle())

window.loadImage(img_ids[1])
app.processEvents()
check("title shows 2/2", "2/2" in window.windowTitle(), window.windowTitle())

# Second image has no annotation -> "car" label dimmed, "dog" not present.
window.label_list.addLabel("car")
window.canvas.shapes = []
window.syncLabelsFromShapes()
car_widget = window.label_list.list_widget.itemWidget(
    window.label_list.list_widget.topLevelItem(0), 0
)
check("label dimmed when absent", car_widget._opacity.opacity() < 1.0,
      car_widget._opacity.opacity())

# ------------------------------------------- Auto-Segment + Convert to BBox
from PySide6.QtCore import QSettings

toolbar = window.toolbar
check("toolbar has Auto-Segment",
      toolbar.auto_segment_action.text() == "Auto-Segment",
      toolbar.auto_segment_action.text())
check("toolbar has Convert to BBox",
      toolbar.convert_to_bbox_action.text().startswith("Convert to BBox"),
      toolbar.convert_to_bbox_action.text())
check("toolbar actions are visible",
      toolbar.auto_segment_action.isVisible()
      and toolbar.convert_to_bbox_action.isVisible())

# Each action needs its own icon: reusing the drawing tools' glyphs made the
# buttons read as duplicate tools.
from annotation_engine.config import ICONS_DIR

check("auto-segment icon exists",
      (ICONS_DIR / "auto-segment.svg").exists())
check("convert-to-bbox icon exists",
      (ICONS_DIR / "convert-to-bbox.svg").exists())


def icon_bytes(name):
    path = ICONS_DIR / name
    return path.read_bytes() if path.exists() else None


check("auto-segment does not reuse the polygon tool icon",
      icon_bytes("auto-segment.svg") not in (
          None, icon_bytes("polygon.svg")),
      "icon file matches polygon.svg")
check("convert-to-bbox does not reuse the bbox tool icon",
      icon_bytes("convert-to-bbox.svg") not in (
          None, icon_bytes("square.svg")),
      "icon file matches square.svg")
check("the two new icons differ from each other",
      icon_bytes("auto-segment.svg") != icon_bytes("convert-to-bbox.svg"))
check("toolbar actions carry the new icons",
      not toolbar.auto_segment_action.icon().isNull()
      and not toolbar.convert_to_bbox_action.icon().isNull())

# ------------------------------------------------ Select Images (batch mode)
select_action = toolbar.select_images_action
check("toolbar has Select Images",
      select_action.text() == "Select Images", select_action.text())
check("Select Images is checkable", select_action.isCheckable())
_action_list = toolbar.actions()
check("Select Images sits right after Delete",
      _action_list.index(select_action)
      == _action_list.index(toolbar.delete_action) + 1)
check("Select Images is available with a project",
      select_action.isEnabled())

view = window.sidebar.image_grid.list_view
opened_events = []
image_selected_events = []
window.sidebar.imageSelected.connect(image_selected_events.append)
window.sidebar.imageDoubleClicked.connect(opened_events.append)


def click_image(row, modifier=Qt.KeyboardModifier.NoModifier):
    idx = view.model().index(row, 0)
    view.scrollTo(idx)
    app.processEvents()
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, modifier,
        view.visualRect(idx).center(),
    )
    app.processEvents()


select_action.setChecked(True)
app.processEvents()
check("toggle turns on grid selection mode", window.sidebar.isSelectMode())
check("selection mode is reflected in the toolbar",
      toolbar.isSelectImagesEnabled())
view.selectionModel().clearSelection()
app.processEvents()
image_selected_events.clear()

click_image(0)
check("a plain click selects without opening the image",
      window.sidebar.getSelectedImageIds() == [img_ids[0]]
      and not image_selected_events,
      (window.sidebar.getSelectedImageIds(), image_selected_events))
click_image(1)
check("a second click adds to the selection",
      sorted(window.sidebar.getSelectedImageIds()) == sorted(img_ids),
      window.sidebar.getSelectedImageIds())
click_image(0)
check("clicking a selected image removes it",
      window.sidebar.getSelectedImageIds() == [img_ids[1]],
      window.sidebar.getSelectedImageIds())

# Double click opens the image but must not disturb the picked set.  Send the
# real Qt order (press, release, double-click) rather than QTest.mouseDClick,
# which reorders the double-click before the press.
first_idx = view.model().index(0, 0)
first_center = view.visualRect(first_idx).center()
QTest.mousePress(
    view.viewport(), Qt.MouseButton.LeftButton,
    Qt.KeyboardModifier.NoModifier, first_center,
)
QTest.mouseRelease(
    view.viewport(), Qt.MouseButton.LeftButton,
    Qt.KeyboardModifier.NoModifier, first_center,
)
app.processEvents()
QApplication.sendEvent(
    view.viewport(),
    QMouseEvent(
        QEvent.Type.MouseButtonDblClick, QPointF(first_center),
        QPointF(first_center), Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    ),
)
app.processEvents()
check("double click still opens the image",
      opened_events == [img_ids[0]], opened_events)
check("double click leaves the selection untouched",
      window.sidebar.getSelectedImageIds() == [img_ids[1]],
      window.sidebar.getSelectedImageIds())

# Annotation refreshes during autosave must not wipe the picked set.
window.sidebar.setSelectedIndices(img_ids)
app.processEvents()
window.sidebar.setAnnotationData({})
app.processEvents()
check("annotation refresh keeps the picked set",
      sorted(window.sidebar.getSelectedImageIds()) == sorted(img_ids),
      window.sidebar.getSelectedImageIds())

select_action.setChecked(False)
app.processEvents()
check("toggling off restores normal click behaviour",
      not window.sidebar.isSelectMode())
image_selected_events.clear()
click_image(0)
check("normal click opens the image again",
      image_selected_events == [img_ids[0]], image_selected_events)

# The scope dropdowns resolve selection / all / current consistently.
check("scope current resolves the open image",
      window._resolveScopeImageIds("current", img_ids) == [window.current_image_id],
      (window.current_image_id, img_ids))
check("scope selected resolves the grid selection",
      window._resolveScopeImageIds("selected", img_ids) == img_ids)
check("scope all resolves every project image",
      sorted(window._resolveScopeImageIds("all", [])) == sorted(img_ids))
check("scope selected ignores ids outside the project",
      window._resolveScopeImageIds("selected", img_ids + [999999]) == img_ids)
check("scope can exclude reference images",
      window._resolveScopeImageIds("selected", img_ids, exclude_ids=[img_ids[0]])
      == [img_ids[1]])

QSettings().remove("annotation/auto_segment")
toolbar.setAutoSegment(False)
check("auto-segment starts off", not toolbar.isAutoSegmentEnabled())
toolbar.auto_segment_action.setChecked(True)
check("auto-segment toggle persists",
      str(QSettings().value("annotation/auto_segment")) == "1",
      QSettings().value("annotation/auto_segment"))
restored = mw.MainWindow()
check("auto-segment is restored on the next start",
      restored.toolbar.isAutoSegmentEnabled(),
      restored.toolbar.isAutoSegmentEnabled())
restored.annotations_dirty = False
restored.close()
QSettings().remove("annotation/auto_segment")
toolbar.setAutoSegment(False)

# Convert to BBox opens a scope dialog; the action stays available whenever a
# project is loaded, since "all images" needs no selection.
window.canvas.loadShapes([
    {"label": "seg", "points": [[10, 10], [60, 10], [60, 40]],
     "shape_type": "polygon"},
])
window.canvas.select_shapes(shapes=[])
window._refreshConvertToBBoxState()
check("convert stays available without a selection",
      toolbar.convert_to_bbox_action.isEnabled())

# The dialog itself does the work; stub it so this test stays headless.
from annotation_engine.ui.dialogs import convert_to_bbox as ctb


class FakeConvertDialog:
    """Stands in for the modal scope dialog."""

    calls = []

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        FakeConvertDialog.calls.append(kwargs)

    def exec(self):
        return 1

    def scope(self):
        return ctb.CONVERT_SCOPE_SHAPES

    def selectedLabels(self):
        return ["seg"]

    def imageIds(self):
        return [window.current_image_id]


mw_auto.ConvertToBBoxDialog = FakeConvertDialog
window.canvas.select_shapes(shapes=[window.canvas.shapes[0]])
window.showConvertToBBox()
app.processEvents()
check("the dialog receives the live canvas shapes",
      FakeConvertDialog.calls
      and FakeConvertDialog.calls[-1]["annotations"][window.current_image_id]
      is not None, FakeConvertDialog.calls[-1].keys())
check("the dialog receives the current selection",
      FakeConvertDialog.calls[-1]["selected_shapes"][0]["shape_type"]
      == "polygon", FakeConvertDialog.calls[-1]["selected_shapes"])
check("convert turned the segment into a box",
      window.canvas.shapes[0].shape_type == "rectangle",
      window.canvas.shapes[0].shape_type)

window.annotations_dirty = False
select_action.setChecked(True)
app.processEvents()
window.closeProject()
app.processEvents()
check("closing a project clears the Select Images toggle",
      not select_action.isChecked() and not window.sidebar.isSelectMode())
window.close()


# --------------------------------------------------- grid cache: project + LRU
# The grid memoises the project row so paint does not query SQLite per tile.
import annotation_engine.ui.widgets.image_grid as grid_mod

_project_calls = {"n": 0}
_real_get_project = grid_mod.get_project


def _counting_get_project(project_id):
    _project_calls["n"] += 1
    return _real_get_project(project_id)


grid_mod.get_project = _counting_get_project
try:
    cpid = dbm.create_project("CacheTest", TMP / "projects")
    cbase = Path(dbm.get_project(cpid)["base_path"])
    (cbase / "images").mkdir(parents=True, exist_ok=True)
    cache_images = []
    for i in range(5):
        p = cbase / "images" / f"c{i}.png"
        pm = QPixmap(40, 30)
        pm.fill(QColor("white"))
        pm.save(str(p))
        iid = dbm.add_image(cpid, f"c{i}.png", f"images/c{i}.png", 40, 30)
        cache_images.append(dbm.get_image(iid))

    cmodel = ImageGridModel(cache_images)
    _project_calls["n"] = 0
    for img in cache_images:
        cmodel.getThumbnail(img)
    check("project row fetched once per grid, not per tile",
          _project_calls["n"] == 1, _project_calls["n"])
finally:
    grid_mod.get_project = _real_get_project

# LRU bound: the thumbnail cache never exceeds CACHE_LIMIT entries.
lru_model = ImageGridModel()
lru_model.CACHE_LIMIT = 3
from collections import OrderedDict as _OD
lru_model.thumbnails = _OD()
for key in range(6):
    lru_model._cachePut(lru_model.thumbnails, key, QPixmap(1, 1))
check("LRU cache respects the limit", len(lru_model.thumbnails) == 3,
      len(lru_model.thumbnails))
check("LRU evicts oldest entries", list(lru_model.thumbnails.keys()) == [3, 4, 5],
      list(lru_model.thumbnails.keys()))
lru_model._cacheGet(lru_model.thumbnails, 3)
lru_model._cachePut(lru_model.thumbnails, 99, QPixmap(1, 1))
check("LRU keeps recently used entries", 3 in lru_model.thumbnails
      and 4 not in lru_model.thumbnails, list(lru_model.thumbnails.keys()))

# --------------------------------------------------- non-blocking decode (PA-1)
# With a decode request wired, paint must not decode inline: it enqueues and
# returns a placeholder.
decode_cpid = dbm.create_project("DecodeTest", TMP / "projects")
d_base = Path(dbm.get_project(decode_cpid)["base_path"])
(d_base / "images").mkdir(parents=True, exist_ok=True)
d_pm = QPixmap(64, 48)
d_pm.fill(QColor("white"))
d_pm.save(str(d_base / "images" / "d.png"))
d_iid = dbm.add_image(decode_cpid, "d.png", "images/d.png", 64, 48)
d_image = dbm.get_image(d_iid)

decode_model = ImageGridModel([d_image])
requested = []
decode_model.setThumbnailRequest(
    lambda image, size: requested.append((image['id'], size)) or True
)
thumb = decode_model.getThumbnail(d_image)
check("decode request enqueues without decoding inline",
      thumb is None and requested and requested[0][0] == d_iid, requested)

# The decoded pixmap is stored and marks the row changed.
decoded_pm = QPixmap(64, 48)
decoded_pm.fill(QColor("red"))
changed_rows = []
decode_model.dataChanged.connect(
    lambda tl, br, roles=None: changed_rows.append((tl.row(), br.row()))
)
decode_model.setDecodedThumbnail(d_iid, decoded_pm)
check("decoded thumbnail is cached",
      decode_model.getThumbnail(d_image) is not None)
check("decoded thumbnail emits dataChanged", changed_rows == [(0, 0)],
      changed_rows)

# A failed decode is not retried on every repaint.
fail_model = ImageGridModel([d_image])
fail_requests = []
fail_model.setThumbnailRequest(
    lambda image, size: fail_requests.append(image['id']) or True
)
fail_model.markThumbnailFailed(d_iid)
fail_model.getThumbnail(d_image)
check("failed decode is not re-requested", fail_requests == [], fail_requests)


# ------------------------------------------------ persistent thumbnail cache
import annotation_engine.services.thumbnail_cache as tc
from annotation_engine.services.thumbnail_prefetcher import _DecodeWorker

c_image = cache_images[0]
c_project = dbm.get_project(cpid)
c_path = tc.thumb_cache_path(c_image, c_project, QSize(180, 180))
check("thumbnail cache path is deterministic",
      c_path is not None and c_path.name.startswith(f"{c_image['id']}_f"),
      c_path)

marker = QPixmap(7, 7)
marker.fill(QColor("magenta"))
tc.save_thumb(c_path, marker)
check("saved thumbnail lands on disk", c_path.exists())

disk_model = ImageGridModel([c_image])
hit = disk_model.getThumbnail(c_image)
check("disk cache serves the cached thumbnail",
      hit is not None and (hit.width(), hit.height()) == (7, 7),
      None if hit is None else (hit.width(), hit.height()))

# A changed source file produces a new fingerprint, so the old entry misses.
c_source = Path(c_project["base_path"]) / c_image["relative_path"]
_stat = os.stat(c_source)
os.utime(c_source, ns=(_stat.st_atime_ns, _stat.st_mtime_ns + 1_000_000_000))
fresh_model = ImageGridModel([c_image])
redecoded = fresh_model.getThumbnail(c_image)
check("a changed file misses the cache and re-decodes",
      redecoded is not None and redecoded.width() != 7,
      None if redecoded is None else redecoded.width())

# The decode worker persists a thumbnail and then serves it from disk.
w_source = cbase / "images" / "w.png"
_w_pm = QPixmap(40, 30)
_w_pm.fill(QColor("blue"))
_w_pm.save(str(w_source))
w_iid = dbm.add_image(cpid, "w.png", "images/w.png", 40, 30)
w_image = dbm.get_image(w_iid)
w_path = tc.thumb_cache_path(w_image, dbm.get_project(cpid), QSize(180, 180))
check("worker cache path starts empty",
      w_path is not None and not w_path.exists(), w_path)
worker = _DecodeWorker()
first = worker._decode(w_image, QSize(180, 180))
check("worker returns a decoded image", first is not None and not first.isNull())
check("worker persists the thumbnail", w_path.exists())
second = worker._decode(w_image, QSize(180, 180))
check("worker serves the cached thumbnail on the second pass",
      second is not None and second.size() == first.size())

tc.purge_thumbnails(image_id=w_iid)
check("purge removes an image's thumbnails", not w_path.exists())

# The size cap evicts oldest-first.
limit_dir = TMP / "thumbs_limit"
limit_dir.mkdir()
for n in range(3):
    p = limit_dir / f"{n}.png"
    pm = QPixmap(10, 10)
    pm.fill(QColor("black"))
    pm.save(str(p))
    os.utime(p, ns=(1_000_000_000 + n, 1_000_000_000 + n))
removed = tc.enforce_limit(limit_bytes=1, root=limit_dir)
check("size cap evicts cached thumbnails", removed == 3, removed)

print()
if failures:
    print(f"FINAL_UI_FAILED: {failures}")
    sys.exit(1)
print("FINAL_UI_OK")
