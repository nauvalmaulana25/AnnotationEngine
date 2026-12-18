"""Headless smoke test for remote-mode readiness across auto-annotate tabs."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_remote_ready_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
config.MODELS_DIR = TMP / "models"
config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
import annotation_engine.utils.encryption as encryption_module
encryption_module.APP_DATA_DIR = TMP
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtCore import QSettings
QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(TMP))
from PySide6.QtWidgets import QApplication, QMessageBox

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


from annotation_engine.services import device as dev
from annotation_engine.services import remote_inference as ri
from annotation_engine.ui.dialogs.auto_annotate.dialog import AutoAnnotateDialog

QSettings().clear()
messages = []
questions = []


def _warn(parent, title, text, *a, **k):
    messages.append((title, text))
    return QMessageBox.Ok


def _question(parent, title, text, *a, **k):
    questions.append((title, text))
    return QMessageBox.No


_orig_warning = QMessageBox.warning
_orig_question = QMessageBox.question
QMessageBox.warning = staticmethod(_warn)
QMessageBox.question = staticmethod(_question)

try:
    dialog = AutoAnnotateDialog(None, None, labels=["cat"])
    dialog.show()
    app.processEvents()
    # Local mode starts with an empty URL panel.
    remote_index = dialog.device_combo.findData(dev.DEVICE_REMOTE)
    local_index = dialog.device_combo.findData(dev.DEVICE_AUTO)
    dialog.device_combo.setCurrentIndex(remote_index)
    app.processEvents()

    # ------------------------------------------------ Grounding DINO readiness
    check("Grounding DINO local preset is disabled in remote mode",
          not dialog.gdino_performance.isEnabled())
    check("Grounding DINO note explains remote execution",
          "remote GPU" in dialog.gdino_device_note.text(),
          dialog.gdino_device_note.text())
    check("Grounding DINO ignores local low_spec choice remotely",
          dialog._lowSpec() is False)

    emitted_gdino = []
    dialog.runGroundingDINO.connect(emitted_gdino.append)
    dialog.gdino_prompt.setText("cat")
    messages.clear()
    dialog._emitGroundingDino()
    check("Grounding DINO requires a remote URL",
          not emitted_gdino
          and any("Remote GPU" in text and "URL" in text
                  for _t, text in messages),
          (emitted_gdino, messages))

    # ------------------------------------------------ MobileSAM readiness
    check("MobileSAM status shows remote worker",
          "remote" in dialog.sam_model_label.text().lower(),
          dialog.sam_model_label.text())
    check("MobileSAM hides local download in remote mode",
          not dialog.sam_download_btn.isVisibleTo(dialog)
          and not dialog.sam_download_btn.isVisible())

    emitted_sam = []
    dialog.runMobileSAM.connect(emitted_sam.append)
    messages.clear()
    dialog._emitMobileSAM()
    check("MobileSAM requires a remote URL",
          not emitted_sam
          and any("Remote GPU" in text and "URL" in text
                  for _t, text in messages),
          (emitted_sam, messages))
    check("MobileSAM does not ask about a local checkpoint remotely",
          not questions, questions)

    # ------------------------------------------------ Prompt OBB readiness
    check("Prompt OBB status names remote GPU, not Local",
          "Remote GPU" in dialog.prompt_obb_status.text()
          and "Local" not in dialog.prompt_obb_status.text(),
          dialog.prompt_obb_status.text())
    check("Prompt OBB hides local download in remote mode",
          not dialog.prompt_obb_download_btn.isVisible())

    emitted_obb = []
    dialog.runPromptObb.connect(emitted_obb.append)
    dialog.prompt_obb_prompt.setText("cat")
    messages.clear()
    dialog._emitPromptObb()
    check("Prompt OBB requires a remote URL",
          not emitted_obb
          and any("Remote GPU" in text and "URL" in text
                  for _t, text in messages),
          (emitted_obb, messages))
    check("Prompt OBB does not ask about local MobileSAM remotely",
          not questions, questions)

    # ------------------------------------------------ YOLO-E readiness
    dialog.yoloe_prompt.setText("cat")
    dialog.refreshYoloeStatus()
    check("YOLO-E remote text mode ignores missing local checkpoint/encoder",
          not dialog._yoloe_model_present
          and not dialog._yoloe_encoder_present
          and dialog.yoloe_btn.isEnabled(),
          (dialog._yoloe_model_present, dialog._yoloe_encoder_present,
           dialog.yoloe_btn.isEnabled()))
    check("YOLO-E status reports remote worker model",
          "remote worker" in dialog.yoloe_model_status.text().lower(),
          dialog.yoloe_model_status.text())
    check("YOLO-E hides local downloads in remote mode",
          not dialog.yoloe_download_model_btn.isVisible()
          and not dialog.yoloe_download_encoder_btn.isVisible())

    emitted_yoloe = []
    dialog.runYoloe.connect(emitted_yoloe.append)
    messages.clear()
    dialog._emitRunYoloe()
    check("YOLO-E requires a remote URL",
          not emitted_yoloe
          and any("Remote GPU" in text and "URL" in text
                  for _t, text in messages),
          (emitted_yoloe, messages))

    # Remote visual mode is unavailable.
    visual_index = dialog.yoloe_prompt_mode.findData("visual")
    dialog.yoloe_prompt_mode.setCurrentIndex(visual_index)
    app.processEvents()
    check("YOLO-E remote visual mode disables Run",
          not dialog.yoloe_btn.isEnabled(),
          dialog.yoloe_btn.isEnabled())
    check("YOLO-E remote visual status explains text-only",
          "text prompts only" in dialog.yoloe_model_status.text().lower(),
          dialog.yoloe_model_status.text())
    messages.clear()
    dialog._emitRunYoloe()
    check("YOLO-E remote visual emit is blocked with a message",
          not emitted_yoloe
          and any("text prompts only" in text.lower()
                  for _t, text in messages),
          (emitted_yoloe, messages))
    text_index = dialog.yoloe_prompt_mode.findData("text")
    dialog.yoloe_prompt_mode.setCurrentIndex(text_index)
    app.processEvents()

    # ------------------------------------------------ YOLO custom local-only note
    check("custom YOLO shows a Phase 2 remote note",
          not dialog.yolo_remote_note.isHidden()
          and "Phase 2" in dialog.yolo_remote_note.text(),
          dialog.yolo_remote_note.text())

    # ------------------------------------------------ configured remote URL
    dialog.remote_url_edit.setText("https://worker.example.com")
    app.processEvents()

    emitted_gdino.clear()
    dialog._emitGroundingDino()
    check("Grounding DINO emits remote payload with URL and low_spec false",
          emitted_gdino
          and emitted_gdino[0].get("device") == "remote"
          and emitted_gdino[0].get("remote_url") == "https://worker.example.com"
          and emitted_gdino[0].get("low_spec") is False,
          emitted_gdino)

    emitted_sam.clear()
    questions.clear()
    dialog._emitMobileSAM()
    check("MobileSAM emits remotely without a local checkpoint",
          emitted_sam and emitted_sam[0].get("device") == "remote"
          and not questions,
          (emitted_sam, questions))

    emitted_obb.clear()
    questions.clear()
    dialog._emitPromptObb()
    check("Prompt OBB emits remotely without a local checkpoint",
          emitted_obb and emitted_obb[0].get("device") == "remote"
          and not questions,
          (emitted_obb, questions))

    emitted_yoloe.clear()
    dialog._emitRunYoloe()
    check("YOLO-E emits remote text payload without local files",
          emitted_yoloe
          and emitted_yoloe[0].get("device") == "remote"
          and emitted_yoloe[0].get("mode") == "text"
          and emitted_yoloe[0].get("remote_url")
          == "https://worker.example.com",
          emitted_yoloe)

    # ------------------------------------------------ back to local restores UI
    dialog.device_combo.setCurrentIndex(local_index)
    app.processEvents()
    if dialog._gdino_low_spec_locked:
        check("local Grounding DINO preset stays locked on low-spec",
              not dialog.gdino_performance.isEnabled())
    else:
        check("local Grounding DINO preset is enabled again",
              dialog.gdino_performance.isEnabled())
    check("local Grounding DINO note no longer mentions remote",
          "remote GPU" not in dialog.gdino_device_note.text().lower(),
          dialog.gdino_device_note.text())
    check("local MobileSAM status is no longer remote",
          "remote" not in dialog.sam_model_label.text().lower(),
          dialog.sam_model_label.text())
    check("local Prompt OBB status says Local again",
          "Local" in dialog.prompt_obb_status.text(),
          dialog.prompt_obb_status.text())
    check("local custom YOLO note is hidden",
          dialog.yolo_remote_note.isHidden(),
          dialog.yolo_remote_note.text())

    dialog.done(0)
finally:
    QMessageBox.warning = _orig_warning
    QMessageBox.question = _orig_question

print()
if failures:
    print(f"FINAL_REMOTE_READINESS_FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_READINESS_OK")
