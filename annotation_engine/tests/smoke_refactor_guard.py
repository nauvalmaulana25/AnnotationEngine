"""Guard test for the code-quality refactor (Section C).

The refactor moves code between files without changing behaviour, so the risk
is a name that quietly disappears: a public method that no longer resolves, a
signal that stopped existing, or a module import that broke.  The other smoke
suites exercise behaviour; this one pins the *contract* that must survive every
step of the move:

* ``MainWindow`` keeps its signals and public entry points, and still builds.
* ``AutoAnnotateDialog`` keeps its signals, its public getters, and the widget
  attributes the other suites reach into.
* Both import styles keep working:
  ``from ...dialogs.auto_annotate import AutoAnnotateDialog`` and
  ``from ...dialogs import auto_annotate as aa``.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_guard_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtCore import SignalInstance
from PySide6.QtWidgets import QApplication

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


# --------------------------------------------------------------- MainWindow
import annotation_engine.ui.main_window as mw

mw.MainWindow.showWelcomeDialog = lambda self: None
mw.MainWindow._prewarmAutoAnnotate = lambda self: None

MAIN_WINDOW_METHODS = [
    # project lifecycle
    "loadProject", "closeProject", "importImages", "importLabels",
    "refreshImageGrid", "returnToWelcome",
    # navigation and image loading
    "loadImage", "navigateImage", "onImageSelected", "onSelectionChanged",
    "eventFilter",
    # label editing
    "syncLabelsFromShapes", "onShapeCreated", "onShapeModified",
    "onShapeDeleted", "onLabelRename", "onInstanceDelete",
    # persistence
    "saveAnnotation", "_flushAutosave", "_markDirty",
    # edit actions
    "undo", "redo", "deleteSelected", "selectAll", "setTool",
    # auto annotate
    "showAutoAnnotate", "runMobileSam", "runYolo", "runYoloe",
    "runKeypoints", "runGroundingDINO", "runPromptObb",
    # background jobs
    "_runBackgroundJob", "onJobStarted", "onJobProgress", "onJobFinished",
    "onJobFailed", "showProgressDialog", "hideProgressDialog",
    # export
    "exportDataset", "_exportImageResolver", "_exportToServer",
    "_exportLocally",
    # grid bulk actions / filters
    "reassignSplitForImages", "deleteSelectedImages", "filterImagesByLabel",
    # panel docks and their title-bar buttons
    "toggleSidebar", "toggleLabelsPanel", "_addDockButtonHints",
    "_refreshDockButtonHints", "_syncPanelToggles",
    # settings / lifecycle
    "showSettings", "applySettings", "restoreSettings", "saveSettings",
    "closeEvent",
]

missing = [name for name in MAIN_WINDOW_METHODS
           if not callable(getattr(mw.MainWindow, name, None))]
check("MainWindow keeps its public methods", not missing, missing)

window = mw.MainWindow()

for signal_name in ("projectLoaded", "imageSelected", "toolChanged"):
    check(f"MainWindow keeps signal {signal_name}",
          isinstance(getattr(window, signal_name, None), SignalInstance),
          type(getattr(window, signal_name, None)).__name__)

check("MainWindow constructs", window is not None)
check("MainWindow builds a canvas", window.canvas is not None)
check("MainWindow builds a sidebar", window.sidebar is not None)
check("MainWindow builds a toolbar", window.toolbar is not None)
check("MainWindow builds both panel docks",
      window.sidebar_dock is not None and window.label_dock is not None)
check("MainWindow owns a job queue", window.job_queue is not None)
window.close()

# --------------------------------------------------------- AutoAnnotateDialog
from annotation_engine.ui.dialogs.auto_annotate import AutoAnnotateDialog
from annotation_engine.ui.dialogs import auto_annotate as aa

check("dialog import style 1 resolves",
      aa.AutoAnnotateDialog is AutoAnnotateDialog)

DIALOG_SIGNALS = [
    "runGroundingDINO", "runPromptObb", "runMobileSAM", "downloadMobileSAM",
    "runKeypoints", "annotateReference", "runYolo", "loadYoloModel",
    "downloadYoloModel", "runYoloe", "downloadYoloeModel",
    "downloadYoloeTextEncoder",
]
DIALOG_GETTERS = [
    "selectedDevice", "selectedLabels", "selectedYoloLabels", "sam_model_present",
    "setLabels", "setPromptObbRunning", "setYoloeRunning", "setYoloRunning",
    "setKeypointsRunning", "setMobileSamRunning", "setGroundingDinoRunning",
    "refreshYoloStatus", "refreshYoloeStatus", "refreshPromptObbStatus",
    "refreshModelStatus", "setYoloModelInfo", "setProgress",
]
missing = [name for name in DIALOG_GETTERS
           if not callable(getattr(AutoAnnotateDialog, name, None))]
check("AutoAnnotateDialog keeps its public methods", not missing, missing)

dialog = AutoAnnotateDialog(labels=["a", "b"])

for signal_name in DIALOG_SIGNALS:
    check(f"AutoAnnotateDialog keeps signal {signal_name}",
          isinstance(getattr(dialog, signal_name, None), SignalInstance),
          type(getattr(dialog, signal_name, None)).__name__)

DIALOG_WIDGETS = [
    "tabs", "gdino_prompt", "prompt_obb_tab", "prompt_obb_prompt",
    "yoloe_tab", "yoloe_page", "yoloe_prompt_mode", "yoloe_reference_list",
    "yoloe_reference_row", "sam_label_boxes", "sam_source", "yolo_scope",
    "keypoints_tab", "keypoints_page", "keypoint_reference_list",
    "keypoint_reference_row", "keypoint_pair_toggle", "keypoint_method",
    "device_combo", "progress_bar", "progress_label",
]
missing = [name for name in DIALOG_WIDGETS
           if getattr(dialog, name, None) is None]
check("AutoAnnotateDialog exposes its tab widgets", not missing, missing)

check("every tab is registered",
      [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())] == [
          "Grounding DINO", "Prompt OBB", "YOLO-E", "MobileSAM", "YOLO",
          "Keypoints",
      ],
      [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())])
dialog.close()

print()
if failures:
    print(f"FINAL_GUARD_FAILED: {failures}")
    sys.exit(1)
print("FINAL_GUARD_OK")
