"""Headless smoke test for the dock title-bar buttons.

Both side panels are ``QDockWidget``s, so Qt adds two icon-only buttons to
each title bar: float/undock and close.  They shipped blank for two reasons:

* the stylesheet gave them padding but no minimum size, so the sub-control
  kept its 10 px default height and clipped the 16 px icon to a sliver;
* the light icon variants used ``stroke="currentColor"``, which Qt's SVG
  renderer paints black instead of the theme's muted grey;
* 24 px buttons had to sit 8 px apart to avoid overlapping, which pushed the
  two icons far apart; 20 px hit areas restore the compact spacing;
* Qt paints dock-title icons at 10 px, so the close glyph is sized to
  rasterize symmetrically at that size instead of shaving its right arms.

Neither button had a tooltip either, so hovering explained nothing.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_dockbuttons_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
config.THUMBNAIL_CACHE_DIR = TMP / "thumbs"
config.DB_IMAGE_CACHE_DIR = TMP / "db_image_cache"
config.DB_IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

import annotation_engine.resources.icons_rc  # noqa: F401  (resource paths)

from PySide6.QtCore import QFile, QIODevice, QPoint, QSize, QSettings
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QAbstractButton

app = QApplication([])
# Keep the test's QSettings out of the user's real configuration.
app.setOrganizationName("AnnotationEngineTest")
app.setApplicationName("AnnotationEngineDockTest")
QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(TMP))

failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


def luminance(hex_colour: str) -> float:
    value = hex_colour.lstrip("#")
    channels = [int(value[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        for c in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(fg: str, bg: str) -> float:
    a, b = luminance(fg), luminance(bg)
    high, low = max(a, b), min(a, b)
    return (high + 0.05) / (low + 0.05)


def painted_colours(icon) -> set:
    """Every opaque colour in the icon, as ``#rrggbb`` strings."""
    image = icon.pixmap(QSize(16, 16)).toImage()
    return {
        image.pixelColor(x, y).name()
        for x in range(image.width())
        for y in range(image.height())
        if image.pixelColor(x, y).alpha() > 128
    }


def is_horizontally_symmetric(icon, size: int = 10) -> bool:
    """Whether the icon mirrors across its vertical axis.

    Qt paints dock-title icons at ``PM_SmallIconSize * 5 / 8`` (10 px), not
    the 16 px we request, so the close glyph has to stay symmetric at 10 px.
    """
    image = icon.pixmap(QSize(size, size)).toImage()
    width = image.width()
    return all(
        abs(image.pixelColor(x, y).alpha()
            - image.pixelColor(width - 1 - x, y).alpha()) <= 12
        for y in range(image.height())
        for x in range(width // 2)
    )


from annotation_engine.ui.theme import LIGHT, DARK, ThemeManager
from annotation_engine.ui.styles import build_stylesheet

# ------------------------------------------------------------ stylesheet rules
def shared_dock_button_rule(sheet: str) -> str:
    """The rule that sizes/positions both dock title buttons."""
    start = sheet.find(
        "QDockWidget::close-button, QDockWidget::float-button"
    )
    if start < 0:
        return ""
    end = sheet.find("}", start)
    return sheet[start:end]


for theme in (LIGHT, DARK):
    sheet = build_stylesheet(theme)
    shared = shared_dock_button_rule(sheet)
    check(f"[{theme.name}] dock buttons get a fixed 20 px hit area",
          "min-width: 20px" in shared
          and "min-height: 20px" in shared
          and "padding: 0" in shared
          and "top: 11px" in shared, shared)
    check(f"[{theme.name}] dock buttons are compact and inset",
          "QDockWidget::close-button { right: 4px; }" in sheet
          and "QDockWidget::float-button { right: 26px; }" in sheet)
    check(f"[{theme.name}] dock buttons have a hover state",
          "QDockWidget::close-button:hover" in sheet)

check("the dark stylesheet points at the dark close icon",
      "close-dark.svg" in build_stylesheet(DARK))
check("the light stylesheet points at the light close icon",
      "close-dark.svg" not in build_stylesheet(LIGHT))

# The compiled resource is what the stylesheet actually loads, so it has to
# carry the regenerated, explicitly coloured SVG rather than currentColor.
for name in (":/icons/close.svg", ":/icons/maximize.svg"):
    handle = QFile(name)
    check(f"{name} is registered", handle.exists())
    handle.open(QIODevice.ReadOnly)
    text = bytes(handle.readAll()).decode("utf-8", "replace")
    handle.close()
    check(f"{name} has an explicit stroke",
          "currentColor" not in text, text[:60])
for name in (":/icons/close-dark.svg", ":/icons/maximize-dark.svg"):
    handle = QFile(name)
    handle.open(QIODevice.ReadOnly)
    text = bytes(handle.readAll()).decode("utf-8", "replace")
    handle.close()
    check(f"{name} has an explicit stroke",
          "currentColor" not in text, text[:60])

# --------------------------------------------------------------- the window
import annotation_engine.ui.main_window as mw

mw.MainWindow.showWelcomeDialog = lambda self: None
mw.MainWindow._prewarmAutoAnnotate = lambda self: None

manager = ThemeManager.instance()
manager.apply("light", persist=False)

window = mw.MainWindow()
window.resize(1100, 700)
window.show()
app.processEvents()

docks = {
    "Images": window.sidebar_dock,
    "Labels": window.label_dock,
}
# The reopen shortcut each panel's close button advertises.
shortcuts = {"Images": "Ctrl+Shift+S", "Labels": "Ctrl+Shift+L"}
check("both panels are docks",
      all(dock is not None for dock in docks.values()), list(docks))

# Every dock exposes both title-bar buttons.
buttons = {}
for panel, dock in docks.items():
    float_button = dock.findChild(
        QAbstractButton, "qt_dockwidget_floatbutton"
    )
    close_button = dock.findChild(
        QAbstractButton, "qt_dockwidget_closebutton"
    )
    buttons[panel] = (float_button, close_button)
    check(f"[{panel}] the float button exists", float_button is not None)
    check(f"[{panel}] the close button exists", close_button is not None)


def inspect(theme):
    """Check sizes, icons and tooltips for both docks in ``theme``."""
    manager.apply(theme.name, persist=False)
    app.processEvents()
    for panel, (float_button, close_button) in buttons.items():
        for label, button in (
            ("float", float_button), ("close", close_button)
        ):
            icon_size = button.iconSize()
            # The regression: an 18x10 sub-control clipped a 16 px icon.
            check(f"[{theme.name}] {panel} {label} button is not clipped",
                  button.width() >= icon_size.width() + 4
                  and button.height() >= icon_size.height() + 4,
                  (button.size(), icon_size))
            check(f"[{theme.name}] {panel} {label} button has an icon",
                  not button.icon().isNull())
            colours = painted_colours(button.icon())
            check(f"[{theme.name}] {panel} {label} icon is not blank",
                  bool(colours), colours)
            check(f"[{theme.name}] {panel} {label} icon is visible",
                  any(contrast(c, theme.bg_secondary) >= 2.0
                      for c in colours),
                  sorted(colours)[:4])
            check(f"[{theme.name}] {panel} {label} icon is not black",
                  "#000000" not in colours, sorted(colours)[:4])
            if label == "close":
                check(f"[{theme.name}] {panel} close icon is symmetric at 10 px",
                      is_horizontally_symmetric(button.icon()))
        dock = docks[panel]
        float_geo = float_button.geometry()
        close_geo = close_button.geometry()
        title_height = dock_offset(dock)
        check(f"[{theme.name}] {panel} title buttons are 20x20",
              float_geo.size() == QSize(20, 20)
              and close_geo.size() == QSize(20, 20),
              (float_geo.size(), close_geo.size()))
        check(f"[{theme.name}] {panel} float button stays inside the title bar",
              float_geo.left() >= 0
              and float_geo.right() < dock.width()
              and float_geo.top() >= 0
              and float_geo.bottom() < title_height,
              (float_geo, dock.width(), title_height))
        check(f"[{theme.name}] {panel} close button stays inside the title bar",
              close_geo.left() >= 0
              and close_geo.right() < dock.width()
              and close_geo.top() >= 0
              and close_geo.bottom() < title_height,
              (close_geo, dock.width(), title_height))
        check(f"[{theme.name}] {panel} title buttons do not overlap",
              close_geo.left() > float_geo.right(),
              (float_geo, close_geo))
        check(f"[{theme.name}] {panel} title buttons keep a gap",
              close_geo.left() - float_geo.right() - 1 >= 2,
              (float_geo, close_geo))
        check(f"[{theme.name}] {panel} close button keeps a right margin",
              close_geo.right() <= dock.width() - 3,
              (close_geo, dock.width()))
        # Hovering draws the button background.  If the right edge is outside
        # the dock, the background is clipped; sampling its rightmost pixel
        # catches the overflow the geometry checks describe.
        QTest.mouseMove(close_button, close_button.rect().center())
        app.processEvents()
        image = dock.grab().toImage()
        hover_x = close_geo.right() - 1
        hover_y = close_geo.center().y()
        hover_colour = (
            image.pixelColor(hover_x, hover_y).name()
            if 0 <= hover_x < image.width() and 0 <= hover_y < image.height()
            else None
        )
        check(f"[{theme.name}] {panel} close hover background is complete",
              hover_colour == theme.bg_tertiary,
              (hover_x, hover_y, hover_colour, theme.bg_tertiary))
        QTest.mouseMove(dock, QPoint(4, 4))
        app.processEvents()
        close_tip = (f"Close the {panel} panel "
                     f"({shortcuts[panel]} reopens it)")
        check(f"[{theme.name}] {panel} close button explains itself",
              close_button.toolTip() == close_tip, close_button.toolTip())
        check(f"[{theme.name}] {panel} close button has an accessible name",
              close_button.accessibleName() == close_tip,
              close_button.accessibleName())
        float_tip = f"Detach the {panel} panel into a floating window"
        check(f"[{theme.name}] {panel} float button explains itself",
              float_button.toolTip() == float_tip,
              float_button.toolTip())
        check(f"[{theme.name}] {panel} float button has an accessible name",
              float_button.accessibleName() == float_tip,
              float_button.accessibleName())
        # The 20 px sub-control must not stretch the title bar: it stays at
        # the 43 px the padded title text already needed.
        check(f"[{theme.name}] {panel} title bar keeps its height",
              title_height <= 48, title_height)


def dock_offset(dock) -> int:
    """How far the dock's content starts below the top of the dock."""
    content = dock.widget()
    if content is None:
        return 0
    return content.mapTo(dock, content.rect().topLeft()).y()


inspect(LIGHT)
inspect(DARK)

# --------------------------------------------- the float tooltip flips state
manager.apply("light", persist=False)
app.processEvents()
float_button = buttons["Images"][0]
float_button.click()
app.processEvents()
check("floating the panel updates the tooltip",
      float_button.toolTip()
      == "Dock the Images panel back into the main window",
      float_button.toolTip())
float_button.click()
app.processEvents()
check("docking the panel restores the tooltip",
      float_button.toolTip()
      == "Detach the Images panel into a floating window",
      float_button.toolTip())

# ------------------------------------------- closing a panel updates the menu
close_button = buttons["Images"][1]
close_button.click()
app.processEvents()
check("the close button hides the panel", window.sidebar_dock.isHidden())
check("closing the panel unchecks the View entry",
      not window.toggle_sidebar_action.isChecked())
window.toggle_sidebar_action.setChecked(True)
app.processEvents()
check("the View entry brings the panel back",
      not window.sidebar_dock.isHidden())
check("the View entry stays checked once the panel is back",
      window.toggle_sidebar_action.isChecked())

window.annotations_dirty = False
window.close()

print()
if failures:
    print(f"FINAL_DOCK_BUTTONS_FAILED: {failures}")
    sys.exit(1)
print("FINAL_DOCK_BUTTONS_OK")
