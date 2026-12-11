"""Headless smoke test for the welcome window layout.

Regression: the recent-projects list was stacked under the action buttons in
a single column.  The window's fixed minimum size was shorter than the
layout's own minimum, so QBoxLayout shrank the list to its floor and painted
the footer row (Back / Settings / Quit) on top of the last visible project.
Rows also used a hard-coded 92 px height, which clipped a wrapped path.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_welcome_layout_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtWidgets import QApplication, QFrame, QLabel, QPushButton

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


from annotation_engine.core.database import add_recent_project
from annotation_engine.ui.welcome_window import WelcomeWindow

SHORT_NAMES = [
    "syauqi ganteng", "sperma", "pipis", "cow detection 2026",
    "tambak udang - batch 3", "kandang ayam",
]
LONG_NAME = (
    "a project with an extremely long descriptive name that wraps onto "
    "several lines"
)

recent_ids = [dbm.create_project(n, TMP / "projects") for n in SHORT_NAMES]
recent_ids.append(dbm.create_project(LONG_NAME, TMP / "projects"))
for pid in recent_ids:
    add_recent_project(pid)


def footer_geometry(window):
    """Return (separator, footer_layout) for the last two top-level items."""
    layout = window.layout()
    separator = layout.itemAt(layout.count() - 2).widget()
    footer = layout.itemAt(layout.count() - 1)
    return separator, footer


def scroll_bottom(window):
    origin = window.recent_scroll.mapTo(
        window, window.recent_scroll.rect().topLeft()
    )
    return origin.y() + window.recent_scroll.height()


def audit(window, tag):
    """Assert the list never runs into the footer, and rows are not clipped."""
    for _ in range(3):
        app.processEvents()

    separator, footer = footer_geometry(window)
    list_bottom = scroll_bottom(window)
    footer_top = footer.geometry().top()
    footer_bottom = footer.geometry().bottom()

    check(f"[{tag}] list ends above the footer separator",
          list_bottom <= separator.geometry().top(),
          (list_bottom, separator.geometry().top()))
    check(f"[{tag}] footer sits below the separator",
          footer_top >= separator.geometry().bottom(),
          (footer_top, separator.geometry().bottom()))
    check(f"[{tag}] footer is fully inside the window",
          footer_bottom <= window.height(),
          (footer_bottom, window.height()))

    clipped = []
    for index, (_, row) in enumerate(window.recent_rows):
        name_label, path_label = row.findChildren(QLabel)[:2]
        for label in (name_label, path_label):
            needed = label.heightForWidth(label.width())
            if needed > label.height():
                clipped.append((index, label.text()[:24], label.height(), needed))
    check(f"[{tag}] no project row is vertically clipped", not clipped, clipped)


window = WelcomeWindow()
window.show()
for _ in range(3):
    app.processEvents()

# ------------------------------------------------------- window minimum size
layout_min = window.layout().minimumSize()
check("window minimum width is the two-column minimum",
      window.minimumWidth() == 900, window.minimumWidth())
check("window minimum height comes from the layout",
      window.minimumHeight() == layout_min.height(),
      (window.minimumHeight(), layout_min.height()))
check("layout minimum never exceeds the window minimum",
      layout_min.height() <= window.minimumHeight(),
      (layout_min.height(), window.minimumHeight()))
check("window is wider than the old single-column dialog",
      window.width() >= 1000, window.width())

# ------------------------------------------------------ footer is its own row
separator, footer = footer_geometry(window)
check("a separator frame divides the footer from the list",
      isinstance(separator, QFrame), type(separator).__name__)
check("the footer row is a layout below the separator",
      footer.layout() is not None)

# --------------------------------------- recent projects live in a scroll area
check("recent projects are in their own scrollable section",
      window.recent_scroll.widget() is window.recent_container)
check("the scroll area cannot scroll sideways",
      window.recent_scroll.horizontalScrollBarPolicy()
      == window.recent_scroll.horizontalScrollBarPolicy().ScrollBarAlwaysOff)

# ---------------------------------------------------- default and small sizes
for width, height in ((1040, 700), (900, window.minimumHeight()), (1240, 820)):
    window.resize(width, height)
    audit(window, f"{width}x{height}")

window.resize(100, 100)
for _ in range(3):
    app.processEvents()
check("the window refuses to shrink below its minimum",
      window.width() == window.minimumWidth()
      and window.height() == window.minimumHeight(),
      window.size().toTuple())
audit(window, "clamped 100x100")

# ------------------------------------------------------------ row heights fit
window.resize(1040, 700)
for _ in range(3):
    app.processEvents()

check("every recent project gets a row",
      window.recentProjectCount() == len(recent_ids),
      (window.recentProjectCount(), len(recent_ids)))
check("rows keep a comfortable minimum height",
      all(row.height() >= 72 for _, row in window.recent_rows),
      [row.height() for _, row in window.recent_rows])

long_pid, long_row = window.recent_rows[0]
name_label, path_label = long_row.findChildren(QLabel)[:2]
check("the long project name wraps onto several lines",
      name_label.height() > 30, name_label.height())
check("the long path is shown in full",
      path_label.text() == dbm.get_project(long_pid)["base_path"],
      path_label.text())
check("the long row grows to fit both labels",
      long_row.height() >= name_label.height() + path_label.height() + 24,
      (long_row.height(), name_label.height(), path_label.height()))

check("each row still has its Delete button",
      all(len(row.findChildren(QPushButton)) == 1
          for _, row in window.recent_rows))

# ---------------------------------------------------------- many vs no projects
extra_ids = [dbm.create_project(f"extra project {i}", TMP / "projects")
             for i in range(6)]
for pid in extra_ids:
    add_recent_project(pid)
window.loadRecentProjects()
for _ in range(3):
    app.processEvents()
check("every project gets a row, past the ten-slot recent cap",
      window.recentProjectCount() == len(recent_ids) + len(extra_ids),
      (window.recentProjectCount(), len(recent_ids) + len(extra_ids)))
check("more than a screenful makes the section scroll",
      window.recent_scroll.verticalScrollBar().maximum() > 0,
      window.recent_scroll.verticalScrollBar().maximum())
audit(window, "many projects")

# A project missing from the recent list must still be reachable: this is the
# regression that hid NVR3_23okt, whose id had been evicted from the capped
# list by projects that were later deleted.
dbm.set_setting("recent_projects", [])
window.loadRecentProjects()
for _ in range(3):
    app.processEvents()
check("an empty recent list still lists every project",
      window.recentProjectCount() == len(recent_ids) + len(extra_ids),
      window.recentProjectCount())
check("the newest project is still first",
      window.recent_rows[0][0] == extra_ids[-1],
      (window.recent_rows[0][0], extra_ids[-1]))

# ------------------------------------------------------------ deleted projects
doomed = dbm.create_project("doomed", TMP / "projects")
add_recent_project(doomed)
check("a new project lands at the front of the recent list",
      dbm.get_recent_projects()[0] == doomed, dbm.get_recent_projects())
dbm.delete_project(doomed)
check("deleting a project prunes its id from the recent list",
      doomed not in dbm.get_recent_projects(), dbm.get_recent_projects())
check("the recent list is not left holding a dead id",
      all(dbm.get_project(pid) for pid in dbm.get_recent_projects()),
      dbm.get_recent_projects())

# A database written by the old code can still hold dead ids; reading it must
# heal the stored value instead of letting tombstones eat the slots.
dbm.set_setting("recent_projects", [9998, extra_ids[0], 9999])
healed = dbm.get_recent_projects()
check("dead ids are dropped when the list is read", healed == [extra_ids[0]],
      healed)
check("the healed list is written back",
      dbm.get_setting("recent_projects", []) == [extra_ids[0]],
      dbm.get_setting("recent_projects", []))

# Only an actually empty database shows the placeholder.
for project in dbm.get_all_projects():
    dbm.delete_project(project['id'])
window.loadRecentProjects()
for _ in range(3):
    app.processEvents()
placeholder = window.recent_layout.itemAt(0).widget()
check("an empty database shows the placeholder row",
      window.recentProjectCount() == 0
      and isinstance(placeholder, QLabel)
      and placeholder.text() == "No recent projects",
      placeholder.text() if isinstance(placeholder, QLabel) else placeholder)
check("an empty history leaves the footer in place",
      footer_geometry(window)[0].isVisible())

# --------------------------------------------------------------- teardown
window.close()

print()
if failures:
    print(f"FINAL_WELCOME_LAYOUT_FAILED: {failures}")
    sys.exit(1)
print("FINAL_WELCOME_LAYOUT_OK")
