"""Headless smoke test for the derived bbox corner handles.

A LabelMe rectangle stores only two diagonal points. The canvas draws the other
two corners as hollow "mock" handles so the box can be resized from any corner,
while the saved shape keeps exactly two points.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_bbox_handles_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication, QScrollArea, QVBoxLayout, QWidget
from PySide6.QtTest import QTest

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


def build_canvas(width=800, height=600):
    host = QWidget()
    host.resize(900, 700)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    area = QScrollArea()
    area.setWidgetResizable(True)
    layout.addWidget(area)

    from annotation_engine.ui.canvas import AnnotationCanvas

    canvas = AnnotationCanvas()
    area.setWidget(canvas)
    host.show()
    app.processEvents()
    pixmap = QPixmap(width, height)
    pixmap.fill(QColor("white"))
    canvas.load_pixmap(pixmap=pixmap)
    app.processEvents()
    return host, area, canvas


def box(label, x0, y0, x1, y1):
    return {"label": label, "shape_type": "rectangle",
            "points": [[x0, y0], [x1, y1]], "flags": {}, "group_id": None,
            "description": "", "mask": None}


def widget_pos(canvas, x, y):
    return canvas.transform_image_point_to_widget(point=QPointF(x, y))


def image_pos(canvas, widget_point):
    return canvas.transform_widget_point_to_image(point=widget_point)


def drag(canvas, from_image, to_image, modifier=Qt.KeyboardModifier.NoModifier):
    # Send the events directly: QTest.mouseMove cannot carry a modifier, and
    # the Shift-square path reads modifiers from every move.
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QMouseEvent

    start = widget_pos(canvas, *from_image)
    end = widget_pos(canvas, *to_image)
    middle = QPointF((start.x() + end.x()) / 2.0, (start.y() + end.y()) / 2.0)

    def send(kind, point, button, buttons):
        event = QMouseEvent(kind, point, point, button, buttons, modifier)
        QApplication.sendEvent(canvas, event)

    send(QEvent.Type.MouseButtonPress, start,
         Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
    send(QEvent.Type.MouseMove, middle,
         Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
    send(QEvent.Type.MouseMove, end,
         Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
    send(QEvent.Type.MouseButtonRelease, end,
         Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
    app.processEvents()


def points_of(canvas, index=0):
    return np.array(canvas.shapes[index].points, dtype=float)


# ------------------------------------------------------------- geometry model
host, area, canvas = build_canvas()
canvas.loadShapes([box("cat", 100, 100, 300, 200)])
canvas.setTool("select")
canvas.zoomFit()
app.processEvents()
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()

shape = canvas.shapes[0]
check("a rectangle stores exactly two points", len(shape.points) == 2,
      shape.points.tolist())
corners = canvas._mockCorners(shape)
check("two derived corners are offered", len(corners) == 2, corners)
check("derived corners are the other diagonal pair",
      sorted(map(tuple, np.round(corners, 6).tolist()))
      == sorted([(300.0, 100.0), (100.0, 200.0)]), corners)
stored = {tuple(np.round(p, 6).tolist()) for p in shape.points}
check("derived corners are not stored on the shape",
      all(tuple(np.round(c, 6).tolist()) not in stored for c in corners),
      (stored, corners))
check("the box reports as resizable", canvas._isResizableBox(shape))

# ------------------------------------------------------------ hover behaviour
corner_widget = widget_pos(canvas, 300, 100)
canvas._refresh_hover_state(pos=image_pos(canvas, corner_widget))
check("hovering a derived corner arms it",
      canvas._mock_hover is not None and canvas._mock_hover[1] == 2,
      canvas._mock_hover)
check("a derived-corner hover exposes no stored vertex",
      canvas._hover.vertex is None, canvas._hover)

stored_widget = widget_pos(canvas, 100, 100)
canvas._refresh_hover_state(pos=image_pos(canvas, stored_widget))
check("hovering a stored corner keeps the real vertex handle",
      canvas._hover.vertex == 0, canvas._hover.vertex)
check("a stored corner does not arm a derived handle",
      canvas._mock_hover is None, canvas._mock_hover)

middle = widget_pos(canvas, 200, 150)
canvas._refresh_hover_state(pos=image_pos(canvas, middle))
check("hovering the body arms nothing", canvas._mock_hover is None,
      canvas._mock_hover)

# ------------------------------------------------------- drag a derived corner
# Corner 2 (300, 100) is diagonally opposite (100, 200), which stays fixed.
drag(canvas, (300, 100), (400, 50))
pts = points_of(canvas)
check("dragging a derived corner keeps two points", len(pts) == 2, pts.tolist())
check("the diagonally opposite corner stays put",
      tuple(np.round(pts[0], 6).tolist()) == (100.0, 200.0), pts.tolist())
check("the grabbed corner lands where it was released",
      abs(pts[1][0] - 400) <= 1.5 and abs(pts[1][1] - 50) <= 1.5, pts.tolist())
saved = canvas.getShapesData()[0]["points"]
check("the saved dict still has exactly two points", len(saved) == 2, saved)
check("the saved dict matches the live shape",
      np.allclose(np.array(saved, dtype=float), pts), (saved, pts.tolist()))

# -------------------------------------------------- drag the other derived one
canvas.loadShapes([box("cat", 100, 100, 300, 200)])
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()
# Corner 3 (100, 200) is diagonally opposite (300, 100), which stays fixed.
drag(canvas, (100, 200), (40, 260))
pts = points_of(canvas)
check("the other derived corner drags too", len(pts) == 2, pts.tolist())
check("its opposite corner stays put",
      tuple(np.round(pts[0], 6).tolist()) == (300.0, 100.0), pts.tolist())
check("it lands where released",
      abs(pts[1][0] - 40) <= 1.5 and abs(pts[1][1] - 260) <= 1.5, pts.tolist())

# --------------------------------------------- dragging past the other corner
canvas.loadShapes([box("cat", 100, 100, 300, 200)])
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()
drag(canvas, (300, 100), (50, 350))
pts = points_of(canvas)
check("dragging past the opposite corner does not crash", len(pts) == 2,
      pts.tolist())
check("the box is normalised after crossing over",
      min(pts[0][0], pts[1][0]) == 50 and max(pts[0][0], pts[1][0]) == 100,
      pts.tolist())
check("the box still has a positive extent",
      abs(pts[0][0] - pts[1][0]) > 0 and abs(pts[0][1] - pts[1][1]) > 0,
      pts.tolist())

# ------------------------------------------------------------- shift = square
canvas.loadShapes([box("cat", 100, 100, 300, 200)])
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()
drag(canvas, (300, 100), (500, 120), Qt.KeyboardModifier.ShiftModifier)
pts = points_of(canvas)
width = abs(pts[0][0] - pts[1][0])
height = abs(pts[0][1] - pts[1][1])
check("shift keeps the box square", abs(width - height) <= 2.0,
      (width, height))
check("shift still keeps two points", len(pts) == 2, pts.tolist())

# ----------------------------------------------------------- undo / redo pair
canvas.loadShapes([box("cat", 100, 100, 300, 200)])
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()
before = points_of(canvas)
drag(canvas, (300, 100), (400, 50))
after = points_of(canvas)
check("the drag changed the geometry", not np.allclose(before, after),
      (before.tolist(), after.tolist()))
check("the drag is undoable", canvas.canUndo())
canvas.undo()
app.processEvents()
undone = points_of(canvas)
check("undo restores the two-point geometry",
      len(undone) == 2 and np.allclose(undone, before), undone.tolist())
check("undo restores exactly two stored points",
      len(canvas.getShapesData()[0]["points"]) == 2)
check("redo is available after undo", canvas.canRedo())
canvas.redo()
app.processEvents()
check("redo brings the resized box back", np.allclose(points_of(canvas), after),
      points_of(canvas).tolist())

# ------------------------------------------- shapeModified fires on a drag
canvas.loadShapes([box("cat", 100, 100, 300, 200)])
canvas.setZoom(1.0)
canvas.reset_view_offset()
canvas.deselect_shape()
app.processEvents()
modified = []
canvas.shapeModified.connect(lambda data: modified.append(data))
drag(canvas, (300, 100), (360, 80))
app.processEvents()
check("resizing an unselected box emits shapeModified", len(modified) == 1,
      len(modified))
check("the emitted shape carries two points",
      modified and len(modified[0]["points"]) == 2,
      modified[0]["points"] if modified else None)
check("resizing selects the box it edited",
      canvas.shapes[0] in canvas.selected_shapes)

# ------------------------------------------ a selected box stays selected
canvas.loadShapes([box("cat", 100, 100, 300, 200)])
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()
canvas.select_shapes(shapes=[canvas.shapes[0]])
canvas._hovered_shape_is_selected = True
drag(canvas, (300, 100), (350, 60))
check("resizing a selected box keeps it selected",
      canvas.shapes[0] in canvas.selected_shapes)

# ------------------------------------- a stored-corner drag is still untouched
canvas.loadShapes([box("cat", 100, 100, 300, 200)])
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()
drag(canvas, (100, 100), (80, 90))
pts = points_of(canvas)
check("dragging a stored corner still edits only that corner",
      abs(pts[0][0] - 80) <= 1.5 and abs(pts[0][1] - 90) <= 1.5, pts.tolist())
check("the opposite stored corner is unchanged",
      tuple(np.round(pts[1], 6).tolist()) == (300.0, 200.0), pts.tolist())

# A box small enough that every corner falls inside one pick radius must not
# let a derived corner steal a stored one: the stored vertex always wins.
canvas.loadShapes([box("tiny", 200, 200, 208, 206)])
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()
drag(canvas, (200, 200), (190, 190))
pts = points_of(canvas)
check("a tiny box still lets a stored corner be grabbed",
      abs(pts[0][0] - 190) <= 1.5 and abs(pts[0][1] - 190) <= 1.5, pts.tolist())
check("the tiny box's opposite corner is untouched",
      tuple(np.round(pts[1], 6).tolist()) == (208.0, 206.0), pts.tolist())

# ------------------------------------------ body drag still moves the whole box
canvas.loadShapes([box("cat", 100, 100, 300, 200)])
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()
drag(canvas, (200, 150), (240, 180))
pts = points_of(canvas)
check("dragging the body still moves both points",
      np.allclose(pts - np.array([[40.0, 30.0], [40.0, 30.0]]),
                  np.array([[100.0, 100.0], [300.0, 200.0]])), pts.tolist())

# ------------------------------------------------------- shapes that opt out
canvas.loadShapes([
    box("cat", 100, 100, 300, 200),
    {"label": "poly", "shape_type": "polygon",
     "points": [[400, 100], [500, 100], [450, 200]], "flags": {},
     "group_id": None, "description": "", "mask": None},
    {"label": "obb", "shape_type": "oriented_rectangle",
     "points": [[400, 300], [500, 300], [500, 400], [400, 400]],
     "flags": {}, "group_id": None, "description": "", "mask": None},
    box("deg", 600, 100, 600, 200),
])
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()

poly, obb, degenerate = canvas.shapes[1], canvas.shapes[2], canvas.shapes[3]
check("a polygon has no derived handles", not canvas._isResizableBox(poly))
check("an oriented box has no derived handles", not canvas._isResizableBox(obb))
check("a zero-width box has no derived handles",
      not canvas._isResizableBox(degenerate))
check("a corner on a polygon is not armed",
      canvas._mockCornerAt(QPointF(500, 100)) is None,
      canvas._mockCornerAt(QPointF(500, 100)))

locked = canvas.shapes[0]
locked.locked = True
check("a locked box has no derived handles", not canvas._isResizableBox(locked))
check("a corner on a locked box is not armed",
      canvas._mockCornerAt(QPointF(300, 100)) is None)
locked.locked = False

canvas.shapes[0].visible = False
check("a hidden box has no derived handles",
      not canvas._isResizableBox(canvas.shapes[0]))
canvas.shapes[0].visible = True

mask_shape = canvas._dictToShape(box("mask", 600, 300, 700, 400))
mask_shape.mask = np.ones((100, 100), dtype=bool)
check("a mask's bbox has no derived handles",
      not canvas._isResizableBox(mask_shape))

# ------------------------------------------------- tools that should not show
canvas.loadShapes([box("cat", 100, 100, 300, 200)])
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()
canvas.setTool("rectangle")
check("the rectangle tool shows no derived handles",
      canvas._mockCornerAt(QPointF(300, 100)) is None)
canvas.setTool("pan")
check("the pan tool shows no derived handles",
      canvas._mockCornerAt(QPointF(300, 100)) is None)
canvas.setTool("select")
check("returning to select re-arms them",
      canvas._mockCornerAt(QPointF(300, 100)) is not None)

host.close()

# ------------------------------------------------------- rendered appearance
host, area, canvas = build_canvas(800, 600)
canvas.loadShapes([box("cat", 100, 100, 300, 200)])
canvas.setTool("select")
canvas.setZoom(1.0)
canvas.reset_view_offset()
app.processEvents()
image = canvas.grab().toImage()

# The real handle is a filled square, the derived one a hollow ring. Sampling
# a pixel diagonally off the corner centre avoids the box outline, which only
# runs along the two axes.
def pixel_at(x, y):
    widget = widget_pos(canvas, x, y)
    return image.pixelColor(int(widget.x()), int(widget.y()))


def brightness(color):
    return (color.red() + color.green() + color.blue()) / 3.0


real_inside = pixel_at(100 + 1.5, 100 + 1.5)
mock_inside = pixel_at(300 + 1.5, 100 + 1.5)
check("the real corner handle is filled",
      brightness(real_inside) < 200, real_inside.name())
check("the derived corner handle is hollow",
      brightness(mock_inside) > 230, mock_inside.name())
check("the two handle styles are visibly different",
      abs(brightness(real_inside) - brightness(mock_inside)) > 30,
      (real_inside.name(), mock_inside.name()))

# The ring itself is drawn in the label colour, so a pixel on the rim is not
# background.
rim = pixel_at(300 + 4.4, 100)
check("the derived handle draws a visible ring",
      brightness(rim) < 245 or rim.alpha() < 255, rim.name())

# Hovering fills the ring in.
canvas._refresh_hover_state(
    pos=image_pos(canvas, widget_pos(canvas, 300, 100))
)
app.processEvents()
lit = canvas.grab().toImage()
lit_inside = lit.pixelColor(
    *widget_pos(canvas, 300 + 1.5, 100 + 1.5).toPoint().toTuple()
)
check("hovering fills the derived handle", brightness(lit_inside) < 220,
      lit_inside.name())

host.close()

print()
if failures:
    print(f"FINAL_BBOX_HANDLES_FAILED: {failures}")
    sys.exit(1)
print("FINAL_BBOX_HANDLES_OK")
