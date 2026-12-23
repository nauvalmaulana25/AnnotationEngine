"""Headless smoke test for the remote connection UI in AutoAnnotateDialog."""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_remote_ui_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
config.MODELS_DIR = TMP / "models"
import annotation_engine.utils.encryption as encryption_module
encryption_module.APP_DATA_DIR = TMP
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtCore import QRect, QSettings
QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(TMP))
from PySide6.QtWidgets import QApplication, QLineEdit, QPushButton, QScrollArea

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


def wait_until(predicate, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


from annotation_engine.services import device as dev
from annotation_engine.services import remote_inference as ri
from annotation_engine.ui.dialogs.auto_annotate import dialog as dialog_module
from annotation_engine.ui.dialogs.auto_annotate.dialog import AutoAnnotateDialog

QSettings().clear()

dialog = AutoAnnotateDialog(None, None, labels=["cat"])
remote_index = dialog.device_combo.findData(dev.DEVICE_REMOTE)
check("remote device is present in the dialog combo",
      remote_index >= 0, [dialog.device_combo.itemText(i)
                          for i in range(dialog.device_combo.count())])
check("remote panel is hidden while device is local",
      dialog.remote_panel.isHidden())

dialog.device_combo.setCurrentIndex(remote_index)
app.processEvents()
check("remote panel becomes visible in remote mode",
      not dialog.remote_panel.isHidden())
check("remote empty URL is called out",
      "enter a server URL" in dialog.device_detail.text()
      and "URL: missing" in dialog.remote_config_status.text(),
      (dialog.device_detail.text(), dialog.remote_config_status.text()))
check("token field hides input by default",
      dialog.remote_token_edit.echoMode() == QLineEdit.EchoMode.Password)

# Token visibility toggle.
dialog.remote_token_toggle.setChecked(True)
check("show toggle reveals token",
      dialog.remote_token_edit.echoMode() == QLineEdit.EchoMode.Normal
      and dialog.remote_token_toggle.text() == "Hide")
dialog.remote_token_toggle.setChecked(False)
check("hide toggle masks token again",
      dialog.remote_token_edit.echoMode() == QLineEdit.EchoMode.Password
      and dialog.remote_token_toggle.text() == "Show")

# URL/token persistence and encrypted storage.
dialog.remote_url_edit.setText("https://worker.example.com/")
dialog.remote_token_edit.setText("secret-token")
dialog._saveRemoteFields()
settings = QSettings()
raw_url = str(settings.value(ri.REMOTE_URL_SETTING_KEY, ""))
raw_token = str(settings.value(ri.REMOTE_TOKEN_SETTING_KEY, ""))
check("remote URL is persisted in QSettings",
      raw_url == "https://worker.example.com/", raw_url)
check("remote token is persisted encrypted, not plaintext",
      raw_token and raw_token != "secret-token"
      and "secret-token" not in raw_token, raw_token)
check("remote token decrypts back to the original",
      dialog._decryptRemoteToken(raw_token) == "secret-token")

# Payload injection in remote mode.
payload = dialog._payload({"prompts": ["cat"]})
check("remote payload includes device, url and token",
      payload.get("device") == "remote"
      and payload.get("remote_url") == "https://worker.example.com/"
      and payload.get("remote_token") == "secret-token",
      payload)

# Test Connection happy path, non-blocking.
_health_calls = []


class FakeClient:
    response = {
        "status": "ok", "device": "cuda:0", "gpu_name": "Tesla T4",
        "vram_gb": 15.0, "loaded_models": [],
    }
    error = None

    def __init__(self, config):
        _health_calls.append(config)

    def health(self):
        time.sleep(0.12)
        if self.error is not None:
            raise self.error
        return dict(self.response)

    def close(self):
        pass


_orig_client = dialog_module.RemoteInferenceClient
dialog_module.RemoteInferenceClient = FakeClient
try:
    dialog.remote_test_btn.click()
    check("Test Connection does not block the UI call",
          dialog.remote_test_btn.isEnabled() is False
          and dialog.remote_config_status.text() == "Testing connection…",
          (dialog.remote_test_btn.isEnabled(),
           dialog.remote_config_status.text()))
    check("Test Connection reaches the worker",
          wait_until(lambda: dialog.remote_test_btn.isEnabled()),
          dialog.remote_config_status.text())
    check("health result appears in device_detail",
          dialog.device_detail.text() == "Connected: Tesla T4 (15.0 GB)",
          dialog.device_detail.text())
    check("health probe used the entered URL and token",
          _health_calls
          and _health_calls[0].url == "https://worker.example.com"
          and _health_calls[0].token == "secret-token"
          and _health_calls[0].max_retries == 0,
          _health_calls)

    # Failure path.
    FakeClient.error = ri.RemoteAuthError("bad token", status_code=401)
    _health_calls.clear()
    dialog.remote_test_btn.click()
    wait_until(lambda: dialog.remote_test_btn.isEnabled())
    check("connection failure is shown in device_detail",
          dialog.device_detail.text().startswith("Connection failed:")
          and "bad token" in dialog.device_detail.text(),
          dialog.device_detail.text())
    FakeClient.error = None

    # Editing fields invalidates the old health summary.
    dialog.remote_url_edit.setText("https://other.example.com")
    check("editing remote fields clears the previous health result",
          "Connected" not in dialog.device_detail.text()
          and "URL: set" in dialog.remote_config_status.text(),
          (dialog.device_detail.text(), dialog.remote_config_status.text()))

    # Empty URL shows a validation error without spawning a probe.
    dialog.remote_url_edit.setText("")
    dialog.remote_test_btn.click()
    check("empty URL fails Test Connection immediately",
          "URL is empty" in dialog.device_detail.text()
          and dialog.remote_test_btn.isEnabled(),
          dialog.device_detail.text())
finally:
    dialog_module.RemoteInferenceClient = _orig_client

# Switching back to local hides the panel and drops remote payload fields.
dialog.remote_url_edit.setText("https://worker.example.com")
local_index = dialog.device_combo.findData(dev.DEVICE_AUTO)
dialog.device_combo.setCurrentIndex(local_index)
app.processEvents()
check("remote panel hides on local device",
      dialog.remote_panel.isHidden())
local_payload = dialog._payload({"prompts": ["cat"]})
check("local payload does not include remote settings",
      "remote_url" not in local_payload and "remote_token" not in local_payload,
      local_payload)

# Performance panel defaults and payload fields.
dialog.device_combo.setCurrentIndex(remote_index)
app.processEvents()
check("remote advanced performance panel is collapsed by default",
      dialog.remote_advanced_panel.isHidden()
      and not dialog.remote_advanced_toggle.isChecked())
check("remote performance controls default to safe values",
      dialog.remote_batch_size_spin.value() == 4
      and dialog.remote_prefetch_spin.value() == 2
      and dialog.remote_inflight_spin.value() == 1
      and dialog.remote_size_spin.value() == 1024
      and not dialog.remote_fp16_check.isChecked(),
      dialog.remotePerformanceSettings())
dialog.remote_advanced_toggle.setChecked(True)
check("toggling advanced shows the remote performance panel",
      not dialog.remote_advanced_panel.isHidden())
perf_payload = dialog._payload({"prompts": ["cat"]})
check("remote payload includes performance fields",
      perf_payload.get("batch_size") == 4
      and perf_payload.get("prefetch") == 2
      and perf_payload.get("max_in_flight") == 1
      and perf_payload.get("max_image_side") == 1024
      and perf_payload.get("use_amp") is False,
      perf_payload)
dialog.remote_batch_size_spin.setValue(2)
dialog.remote_prefetch_spin.setValue(1)
dialog.remote_inflight_spin.setValue(2)
dialog.remote_size_spin.setValue(640)
dialog.remote_fp16_check.setChecked(True)
changed_payload = dialog._payload({"prompts": ["cat"]})
check("changed performance values are included in payload",
      changed_payload.get("batch_size") == 2
      and changed_payload.get("prefetch") == 1
      and changed_payload.get("max_in_flight") == 2
      and changed_payload.get("max_image_side") == 640
      and changed_payload.get("use_amp") is True,
      changed_payload)

# Closing the dialog saves fields even if editingFinished did not fire.
dialog.device_combo.setCurrentIndex(remote_index)
dialog.remote_url_edit.setText("https://saved-on-close.example.com")
dialog.remote_token_edit.setText("close-token")
dialog.done(0)
app.processEvents()
check("closing the dialog persists remote URL",
      QSettings().value(ri.REMOTE_URL_SETTING_KEY, "")
      == "https://saved-on-close.example.com",
      QSettings().value(ri.REMOTE_URL_SETTING_KEY, ""))
raw_close = str(QSettings().value(ri.REMOTE_TOKEN_SETTING_KEY, ""))
check("closing the dialog persists encrypted token",
      raw_close and "close-token" not in raw_close
      and dialog._decryptRemoteToken(raw_close) == "close-token",
      raw_close)

# Reopening restores the saved connection fields.
dialog2 = AutoAnnotateDialog(None, None, labels=["cat"])
check("reopened dialog restores URL and token",
      dialog2.remote_url_edit.text()
      == "https://saved-on-close.example.com"
      and dialog2.remote_token_edit.text() == "close-token",
      (dialog2.remote_url_edit.text(), dialog2.remote_token_edit.text()))
check("reopened dialog restores performance settings",
      dialog2.remote_batch_size_spin.value() == 2
      and dialog2.remote_prefetch_spin.value() == 1
      and dialog2.remote_inflight_spin.value() == 2
      and dialog2.remote_size_spin.value() == 640
      and dialog2.remote_fp16_check.isChecked(),
      dialog2.remotePerformanceSettings())
dialog2.done(0)

# ------------------------------------------- advanced panel stays on screen
def pump(rounds=6):
    for _ in range(rounds):
        app.processEvents()


def close_button(dialog):
    for button in dialog.findChildren(QPushButton):
        if button.text() == "Close":
            return button
    return None


dialog3 = AutoAnnotateDialog(None, None, labels=["cat"])
dialog3.show()
pump()
check("the dialog body lives in a scroll area",
      isinstance(dialog3.content_scroll, QScrollArea)
      and dialog3.content_scroll.widgetResizable())
close_btn = close_button(dialog3)
check("the Close row stays outside the scrolling body",
      close_btn is not None
      and not dialog3.content_scroll.isAncestorOf(close_btn)
      and close_btn.isVisible())

dialog3.device_combo.setCurrentIndex(
    dialog3.device_combo.findData(dev.DEVICE_REMOTE)
)
pump()
dialog3.remote_advanced_toggle.setChecked(True)
pump()
avail = app.primaryScreen().availableGeometry()
frame = dialog3.frameGeometry()
check("expanding Advanced never pushes the dialog off screen",
      frame.top() >= avail.top() and frame.bottom() <= avail.bottom()
      and frame.left() >= avail.left() and frame.right() <= avail.right(),
      (frame.getRect(), avail.getRect()))
check("the Close button remains inside the visible dialog",
      close_btn is not None
      and dialog3.rect().contains(
          close_btn.mapTo(dialog3, close_btn.rect().center())
      )
      and close_btn.mapToGlobal(close_btn.rect().bottomLeft()).y()
      <= avail.bottom(),
      (close_btn.geometry() if close_btn else None, dialog3.size().toTuple()))
check("a short screen falls back to scrolling the dialog body",
      dialog3.height() <= avail.height() - 2 * 16
      and dialog3.content_scroll.verticalScrollBar().maximum() > 0,
      (dialog3.height(), dialog3.content_scroll.verticalScrollBar().maximum()))

# When there is room, expanding grows the dialog instead of scrolling.
dialog3.remote_advanced_toggle.setChecked(False)
pump()
dialog3._screen_available_geometry = lambda: QRect(0, 0, 1920, 1200)
dialog3.resize(700, 680)
pump()
dialog3.remote_advanced_toggle.setChecked(True)
pump()
check("with room available Advanced grows the dialog",
      dialog3.height() > 680, dialog3.height())
check("growth avoids a scrollbar when everything fits",
      dialog3.content_scroll.verticalScrollBar().maximum() == 0,
      (dialog3.height(),
       dialog3.content_scroll.verticalScrollBar().maximum()))
dialog3.remote_advanced_toggle.setChecked(False)
pump()
check("collapsing Advanced restores the previous height",
      dialog3.height() == 680, dialog3.height())
dialog3.done(0)

print()
if failures:
    print(f"FINAL_REMOTE_UI_FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_UI_OK")
