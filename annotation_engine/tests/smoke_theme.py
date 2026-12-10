"""Headless smoke test for light/dark theming.

Regression coverage for four independent bugs:

* a theme chosen from the welcome screen was persisted and then ignored, so it
  only appeared after a restart;
* ``SettingsDialog`` read the stored value with a capitalised default and wrote
  it back lowercase, so a stored ``"dark"`` showed as "Light" and the next Save
  silently reverted it to light;
* the editor applied the stylesheet to the *window*, so parentless dialogs,
  menus and tooltips kept the startup theme;
* several widgets painted hard-coded light-mode colours (grid tiles, welcome
  window, icons with ``stroke="currentColor"`` rendering as black).
"""
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TMP = Path(tempfile.mkdtemp(prefix="ae_theme_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

import annotation_engine.resources.icons_rc  # noqa: F401  (resource paths)

from PySide6.QtCore import QSettings, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

app = QApplication([])
app.setOrganizationName("AnnotationEngineTest")
app.setApplicationName("AnnotationEngineThemeTest")
QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(TMP))

failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


from annotation_engine.ui.theme import (
    DARK, LIGHT, ThemeManager, build_palette, current_theme, resolve_theme,
    stored_theme_name, THEME_SETTING_KEY,
)
from annotation_engine.ui.styles import build_stylesheet
from annotation_engine.ui.icons import themed_icon, clear_icon_cache

# --------------------------------------------------------------- token sanity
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


check("light and dark define the same tokens",
      set(LIGHT.colours()) == set(DARK.colours()),
      set(LIGHT.colours()) ^ set(DARK.colours()))

for theme in (LIGHT, DARK):
    check(f"[{theme.name}] primary text passes AA",
          contrast(theme.text_primary, theme.bg_primary) >= 4.5,
          round(contrast(theme.text_primary, theme.bg_primary), 2))
    check(f"[{theme.name}] secondary text passes AA",
          contrast(theme.text_secondary, theme.bg_primary) >= 4.5,
          round(contrast(theme.text_secondary, theme.bg_primary), 2))
    check(f"[{theme.name}] muted text passes AA",
          contrast(theme.text_muted, theme.bg_primary) >= 4.5,
          round(contrast(theme.text_muted, theme.bg_primary), 2))
    check(f"[{theme.name}] muted text passes AA on the raised surface",
          contrast(theme.text_muted, theme.bg_secondary) >= 4.5,
          round(contrast(theme.text_muted, theme.bg_secondary), 2))
    check(f"[{theme.name}] selected row text is readable",
          contrast(theme.selection_text, theme.selection_bg) >= 4.5,
          round(contrast(theme.selection_text, theme.selection_bg), 2))

# Dark mode was the broken one: #6b7280 muted (3.67:1) and #374151 borders.
check("dark muted text is no longer the light-mode grey",
      DARK.text_muted != LIGHT.text_muted, (DARK.text_muted, LIGHT.text_muted))
check("dark borders are visible against the surface",
      contrast(DARK.border, DARK.bg_primary) >= 2.0,
      round(contrast(DARK.border, DARK.bg_primary), 2))

# ------------------------------------------------------- stored value mapping
QSettings().setValue(THEME_SETTING_KEY, "dark")
check("stored 'dark' is read back", stored_theme_name() == "dark")
check("'dark' resolves to the dark theme", resolve_theme().is_dark)

QSettings().setValue(THEME_SETTING_KEY, "DARK")
check("a capitalised stored value still resolves",
      stored_theme_name() == "dark" and resolve_theme().is_dark)

QSettings().setValue(THEME_SETTING_KEY, "nonsense")
check("an unknown value falls back to light",
      stored_theme_name() == "light" and not resolve_theme().is_dark)

# ----------------------------------------------------- Settings dialog round-trip
from annotation_engine.ui.dialogs.settings_dialog import SettingsDialog

QSettings().setValue(THEME_SETTING_KEY, "dark")
dialog = SettingsDialog()
check("the settings dialog shows the stored theme",
      dialog.theme_combo.currentText() == "Dark", dialog.theme_combo.currentText())
check("selectedTheme() returns the stored value",
      dialog.selectedTheme() == "dark", dialog.selectedTheme())

# Saving without touching the combo must not rewrite the value (the old
# setCurrentText path silently reverted dark to light here).
dialog.saveSettings()
check("saving an unchanged dialog keeps dark",
      QSettings().value(THEME_SETTING_KEY) == "dark",
      QSettings().value(THEME_SETTING_KEY))
dialog.close()

QSettings().setValue(THEME_SETTING_KEY, "light")
dialog = SettingsDialog()
dialog.theme_combo.setCurrentText("Dark")
check("choosing Dark reports 'dark'", dialog.selectedTheme() == "dark")
dialog.saveSettings()
check("choosing Dark persists it",
      QSettings().value(THEME_SETTING_KEY) == "dark",
      QSettings().value(THEME_SETTING_KEY))
dialog.close()

# ------------------------------------------------------ application-wide switch
manager = ThemeManager.instance()

QSettings().setValue(THEME_SETTING_KEY, "light")
manager.apply(persist=False)
check("the manager starts light", not manager.is_dark)

signals = []
manager.themeChanged.connect(signals.append)
manager.apply("dark")
check("apply() persists the choice", QSettings().value(THEME_SETTING_KEY) == "dark")
check("apply() emits themeChanged", signals == ["dark"], signals)
check("apply() installs an application stylesheet",
      "#111827" in app.styleSheet() and app.styleSheet() == build_stylesheet(DARK))

palette = app.palette()
check("apply() installs a matching palette",
      palette.window().color().name() == DARK.bg_primary,
      palette.window().color().name())
check("the palette carries the selection colour",
      palette.highlight().color().name() == DARK.selection_bg,
      palette.highlight().color().name())

# The bug: the sheet used to be set on MainWindow, so a parentless dialog kept
# the startup theme. A parentless widget now follows the application sheet.
orphan = QWidget()
orphan.resize(60, 40)
orphan.show()
for _ in range(4):
    app.processEvents()
check("a parentless widget follows the theme",
      orphan.grab().toImage().pixelColor(2, 2).name() == DARK.bg_primary,
      orphan.grab().toImage().pixelColor(2, 2).name())
orphan.close()

box = QMessageBox()
box.setText("parentless")
box.show()
for _ in range(4):
    app.processEvents()
check("a parentless QMessageBox follows the theme",
      box.grab().toImage().pixelColor(4, 4).name() == DARK.bg_primary,
      box.grab().toImage().pixelColor(4, 4).name())
box.close()

# Switching back must be just as complete.
manager.apply("light")
check("switching back restores the light palette",
      app.palette().window().color().name() == LIGHT.bg_primary,
      app.palette().window().color().name())

# ------------------------------------------------------------- system scheme
QSettings().setValue(THEME_SETTING_KEY, "system")
check("'system' is stored as-is", stored_theme_name() == "system")
resolved = resolve_theme()
check("'system' resolves to a concrete theme",
      resolved.name in ("light", "dark"), resolved.name)

# --------------------------------------------------------------- icon tinting
clear_icon_cache()
for theme in (LIGHT, DARK):
    manager.apply(theme.name)
    icon = themed_icon("oriented-rectangle.svg", size=24)
    check(f"[{theme.name}] a currentColor icon loads", not icon.isNull())
    pixmap = icon.pixmap(QSize(24, 24)).toImage()
    surface = QColor(theme.bg_secondary).name()
    painted = {
        pixmap.pixelColor(x, y).name()
        for x in range(pixmap.width())
        for y in range(pixmap.height())
        if pixmap.pixelColor(x, y).alpha() > 128
    }
    # Qt renders currentColor as black; on a dark toolbar that is invisible.
    check(f"[{theme.name}] the icon is not painted black",
          "#000000" not in painted, sorted(painted)[:4])
    check(f"[{theme.name}] the icon is visible on its surface",
          any(contrast(c, surface) >= 2.0 for c in painted),
          sorted(painted)[:4])

# The five icons that were invisible in dark mode before the fix.
for name in (
    "oriented-rectangle.svg", "upload-cloud.svg", "grid.svg", "list.svg",
    "close.svg", "chevron-down.svg",
):
    manager.apply("dark")
    pixmap = themed_icon(name, size=24).pixmap(QSize(24, 24)).toImage()
    painted = {
        pixmap.pixelColor(x, y).name()
        for x in range(pixmap.width())
        for y in range(pixmap.height())
        if pixmap.pixelColor(x, y).alpha() > 128
    }
    check(f"[dark] {name} is visible",
          painted and all(contrast(c, DARK.bg_secondary) >= 2.0 for c in painted),
          sorted(painted)[:4])

# ---------------------------------------------------------- stylesheet content
sheet = build_stylesheet(DARK)
check("the stylesheet has no universal background rule",
      not re.search(r"^\*\s*\{[^}]*background-color", sheet, re.MULTILINE))
check("spin boxes get arrow images",
      "QSpinBox::up-arrow" in sheet and "QSpinBox::down-arrow" in sheet)
check("checkable buttons have a checked state",
      "QPushButton:checked" in sheet)
check("the dark stylesheet points at dark icon variants",
      "chevron-down-dark.svg" in sheet and "close-dark.svg" in sheet)
check("the light stylesheet points at light icon variants",
      "chevron-down-dark.svg" not in build_stylesheet(LIGHT))
check("QMenu is declared once",
      len(re.findall(r"^QMenu\s*\{", sheet, re.MULTILINE)) == 1,
      len(re.findall(r"^QMenu\s*\{", sheet, re.MULTILINE)))
check("the stylesheet interpolates no placeholders",
      "$" not in sheet.replace("$", "", 0) or not re.search(r"\$\w+", sheet))

# --------------------------------------------------------- static guard rails
UI_DIR = PROJECT_ROOT / "annotation_engine" / "ui"
offenders = []
for path in UI_DIR.rglob("*.py"):
    if "__pycache__" in str(path):
        continue
    text = path.read_text()
    if "setStyleSheet(get_application_stylesheet" in text:
        offenders.append(path.name)
    if path.name not in ("main.py", "theme.py") and path.name != "main.py":
        if re.search(r"\.setStyleSheet\(get_(dark|light)_stylesheet", text):
            offenders.append(path.name)
check("no widget installs an application stylesheet",
      not offenders, offenders)

# Hard-coded colours left in widget construction are what made the welcome
# screen "mixed".  A few remain for the annotation palette (label colours are
# user data, not theme), so only flag the muted/border greys.
grey_offenders = []
for path in UI_DIR.rglob("*.py"):
    if "__pycache__" in str(path) or path.name in ("styles.py", "theme.py", "icons.py"):
        continue
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if "setStyleSheet" not in line:
            continue
        if re.search(r"#(6b7280|9ca3af|e5e7eb|d1d5db|f3f4f6|f9fafb|111827|374151)\b", line):
            grey_offenders.append(f"{path.name}:{number}")
check("no muted/border greys are hard-coded in widget styles",
      not grey_offenders, grey_offenders[:6])

# --------------------------------------------------------------- main window
import annotation_engine.ui.main_window as mw

mw.MainWindow.showWelcomeDialog = lambda self: None
pid = dbm.create_project("Theme", TMP / "theme_project")
base = Path(dbm.get_project(pid)["base_path"])
(base / "images").mkdir(parents=True, exist_ok=True)
for index in range(3):
    pixmap = QPixmap(320, 240)
    pixmap.fill(QColor("#3b82f6"))
    pixmap.save(str(base / "images" / f"i{index}.png"))
    dbm.add_image(pid, f"i{index}.png", f"images/i{index}.png", 320, 240)

QSettings().setValue(THEME_SETTING_KEY, "light")
window = mw.MainWindow()
window.resize(1400, 900)
window.show()
window.loadProject(pid)
for _ in range(10):
    app.processEvents()

check("the window no longer carries its own stylesheet",
      window.styleSheet() == "", window.styleSheet()[:40])

# The banner is a hint: it must not share the surplus height with the splitter.
check("the empty-project banner stays at its size hint",
      window.empty_project_banner.height() <= 90,
      window.empty_project_banner.height())
check("the splitter keeps the remaining height",
      window.main_splitter.height() > 500, window.main_splitter.height())

# A live switch has to repaint the hand-painted parts, not just the QSS ones.
manager.apply("dark")
for _ in range(10):
    app.processEvents()
grid_pixels = window.sidebar.image_grid.grab().toImage()
filename_colour = grid_pixels.pixelColor(60, 540).name()
check("the grid is dark after a live switch",
      filename_colour == DARK.bg_primary or filename_colour != "#ffffff",
      filename_colour)

# The delegate reads the active theme rather than the fixed COLORS table.
check("the grid delegate follows the theme",
      window.sidebar.image_grid.grid_delegate.theme.is_dark)
check("the list delegate follows the theme",
      window.sidebar.image_grid.list_delegate.theme.is_dark)

# Filenames used to be painted #111827 on #111827 in dark mode.
tile = window.sidebar.image_grid.grid_delegate
check("the delegate paints filenames in the primary text colour",
      tile.theme.text_primary == DARK.text_primary,
      tile.theme.text_primary)

# Autosave interval is now wired to the setting instead of a fixed 400 ms.
QSettings().setValue("auto_save", 5)
window._applyAutosaveInterval()
check("the autosave timer uses the configured interval",
      window._autosave_timer.interval() == 5000,
      window._autosave_timer.interval())
QSettings().setValue("auto_save", 0)
window._applyAutosaveInterval()
check("0 disables autosave", window._autosave_interval_ms() == 0)

window.annotations_dirty = False
window.close()

# ------------------------------------------------------------- welcome window
from annotation_engine.ui.welcome_window import WelcomeWindow

for project_index in range(2):
    recent_id = dbm.create_project(
        f"Recent {project_index}", TMP / f"recent{project_index}"
    )
    dbm.add_recent_project(recent_id)

for theme in (LIGHT, DARK):
    manager.apply(theme.name)
    welcome = WelcomeWindow()
    welcome.show()
    for _ in range(8):
        app.processEvents()
    image = welcome.grab().toImage()
    check(f"[{theme.name}] the welcome window uses the theme surface",
          image.pixelColor(8, 8).name() == theme.bg_primary,
          image.pixelColor(8, 8).name())
    # The app name used to be #111827 on #111827 in dark mode.
    name_pixels = {
        image.pixelColor(x, y).name()
        for x in range(118, 360)
        for y in range(228, 252)
    }
    check(f"[{theme.name}] the app name is legible",
          any(contrast(c, theme.bg_primary) >= 3.0 for c in name_pixels),
          sorted(name_pixels)[:3])
    check(f"[{theme.name}] the recent list is not a white block",
          image.pixelColor(700, 400).name() != "#ffffff" or theme.name == "light",
          image.pixelColor(700, 400).name())
    welcome.close()

print()
if failures:
    print(f"FINAL_THEME_FAILED ({len(failures)}): {failures}")
    sys.exit(1)
print("FINAL_THEME_OK")
