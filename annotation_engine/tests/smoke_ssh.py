"""Headless smoke test for SSH (remote) projects: schema, client, fetch, sync."""
import os
import sqlite3
import stat
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_ssh_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
config.SSH_CACHE_DIR = TMP / "ssh_cache"
config.SSH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH
# Keep the encryption key for stored SSH secrets inside this test folder.
import annotation_engine.utils.encryption as encryption_module
encryption_module.APP_DATA_DIR = TMP

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QEventLoop, QTimer, QSettings

app = QApplication([])
app.setOrganizationName("AnnotationEngineSSHTest")
app.setApplicationName("AnnotationEngineSSHTest")
QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(TMP))
failures = []


def wait(ms: int):
    """Run the event loop for a moment so queued job signals are delivered."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait_until(predicate, timeout=20.0, step=50):
    """Spin the event loop until ``predicate`` is true (or time runs out)."""
    waited = 0
    while not predicate():
        if waited >= timeout * 1000:
            return False
        wait(step)
        app.processEvents()
        waited += step
    return True


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


# ------------------------------------------------------------- schema migration
old_db = TMP / "old.db"
conn = sqlite3.connect(old_db)
conn.execute(
    "CREATE TABLE projects (id INTEGER PRIMARY KEY, name TEXT, description TEXT, "
    "base_path TEXT, created_at TIMESTAMP, updated_at TIMESTAMP)"
)
conn.commit()
conn.close()

from annotation_engine.core.database import Database

migrated = Database(old_db)
cols = {row["name"] for row in migrated.fetch_all("PRAGMA table_info(projects)")}
check("migration adds remote columns",
      {"remote_host", "remote_port", "remote_user", "remote_dir",
       "remote_secret"} <= cols, cols)


# -------------------------------------------------------------- remote project
from annotation_engine.core.database import (
    add_image, create_remote_project, get_project, get_project_images,
)

cache = TMP / "cache"
pid = create_remote_project(
    "Remote", cache, "127.0.0.1", 22, "user", "/data/images", "secret",
)
project = get_project(pid)
check("remote project stored", project["remote_host"] == "127.0.0.1"
      and project["remote_user"] == "user" and project["remote_dir"] == "/data/images",
      project)
check("remote project cache is base_path",
      Path(project["base_path"]) == cache, project["base_path"])
img_id = add_image(pid, "a.jpg", "sub/a.jpg", None, None, 123, None)
image = get_project_images(pid)[0]
check("remote image keeps relative path", image["relative_path"] == "sub/a.jpg")


# ------------------------------------------------------------- secret roundtrip
from annotation_engine.services.ssh_client import (
    SSHClient, decode_secret, encode_secret,
)

password, key_file = decode_secret(encode_secret("hunter2", "/keys/id_rsa"))
check("secret password roundtrip", password == "hunter2", password)
check("secret key file roundtrip", key_file == "/keys/id_rsa", key_file)

# --------------------------------------------------- saved SSH credentials
from annotation_engine.services.ssh_credentials import (
    SETTINGS_KEY, find_connection, save_connection, saved_connections,
)
from annotation_engine.ui.dialogs.ssh_import import SSHImportDialog

QSettings().remove(SETTINGS_KEY)
check("saving a connection succeeds",
      save_connection("Example.COM", 2200, "alice", "s3cret!", "/keys/a"))
connections = saved_connections()
check("saved connection roundtrips",
      connections and connections[0]["host"] == "Example.COM"
      and connections[0]["port"] == 2200
      and connections[0]["username"] == "alice"
      and connections[0]["password"] == "s3cret!"
      and connections[0]["key_file"] == "/keys/a",
      connections[:1])
raw_settings = str(QSettings().value(SETTINGS_KEY, ""))
check("the password is not stored in plaintext",
      "s3cret!" not in raw_settings, raw_settings)
check("saved connection matches case-insensitively",
      (find_connection("example.com") or {}).get("password") == "s3cret!",
      find_connection("example.com"))
save_connection("example.com", 2200, "alice", "newpass", "")
connections = [
    item for item in saved_connections() if item["host"] == "example.com"
]
check("re-saving updates the existing entry instead of duplicating",
      len(connections) == 1 and connections[0]["password"] == "newpass",
      connections)
save_connection("example.com", 2200, "bob", "bobpass", "")
connections = [
    item for item in saved_connections() if item["host"] == "example.com"
]
check("a second username on the same host is a separate entry",
      len(connections) == 2, connections)
check("lookup narrows by username",
      (find_connection("example.com", username="bob") or {}).get("password")
      == "bobpass"
      and (find_connection("example.com", username="alice") or {}).get("password")
      == "newpass")
check("most recent connection comes first",
      saved_connections()[0]["username"] == "bob", saved_connections())
save_connection("other.host", 22, "carol", "c", "")
check("another host is remembered too",
      (find_connection("other.host") or {}).get("username") == "carol")
# Corrupt settings must be ignored rather than break the dialog.
QSettings().setValue(SETTINGS_KEY, "not-json")
check("corrupt saved credentials are ignored",
      find_connection("example.com") is None
      and find_connection("other.host") is None,
      saved_connections())
QSettings().remove(SETTINGS_KEY)
# Credentials already stored on remote-project rows prefill older projects.
project_connection = find_connection("127.0.0.1", username="user")
check("existing remote project credentials are offered as a fallback",
      project_connection is not None
      and project_connection["username"] == "user",
      project_connection)

# Dialog prefills the most recently saved server and shows the history list.
QSettings().remove(SETTINGS_KEY)
save_connection("first.example", 2201, "alice", "firstpass", "/keys/first")
save_connection("second.example", 2202, "bob", "secondpass", "/keys/second")
dialog = SSHImportDialog()
check("dialog opens prefilled with the latest connection",
      dialog.host_combo.currentText() == "second.example"
      and dialog.port_spin.value() == 2202
      and dialog.user_edit.text() == "bob"
      and dialog.password_edit.text() == "secondpass"
      and dialog.key_edit.text() == "/keys/second",
      (dialog.host_combo.currentText(), dialog.port_spin.value(),
       dialog.user_edit.text()))
labels = [dialog.host_combo.itemText(i)
          for i in range(dialog.host_combo.count())]
check("history dropdown lists saved servers, most recent first",
      labels == ["bob@second.example:2202", "alice@first.example:2201"],
      labels)
dialog.dir_edit.setText("/keep/this/dir")
dialog.host_combo.setCurrentIndex(1)
dialog.host_combo.activated.emit(1)
check("picking a history row fills that server's credentials",
      dialog.host_combo.currentText() == "first.example"
      and dialog.port_spin.value() == 2201
      and dialog.user_edit.text() == "alice"
      and dialog.password_edit.text() == "firstpass"
      and dialog.key_edit.text() == "/keys/first",
      (dialog.host_combo.currentText(), dialog.port_spin.value(),
       dialog.user_edit.text()))
check("picking a history row leaves the remote directory alone",
      dialog.dir_edit.text() == "/keep/this/dir", dialog.dir_edit.text())
dialog.host_combo.setEditText("FIRST.example")
dialog.host_combo.lineEdit().editingFinished.emit()
check("editing the host fills that server's saved credentials",
      dialog.port_spin.value() == 2201
      and dialog.user_edit.text() == "alice"
      and dialog.password_edit.text() == "firstpass"
      and dialog.key_edit.text() == "/keys/first",
      (dialog.host_combo.currentText(), dialog.port_spin.value(),
       dialog.user_edit.text()))
dialog.host_combo.setEditText("unknown.example")
dialog.host_combo.lineEdit().editingFinished.emit()
check("an unknown host leaves the entered details untouched",
      dialog.user_edit.text() == "alice"
      and dialog.password_edit.text() == "firstpass",
      (dialog.user_edit.text(), dialog.password_edit.text()))
dialog.close()

# Successful connections are saved and appear in the history immediately.
class _FakeDialogClient:
    def __init__(self, fail=False):
        self.fail = fail
        self.closed = False
    def connect(self):
        if self.fail:
            from annotation_engine.services.ssh_client import SSHConnectionError
            raise SSHConnectionError("denied")
        return self
    def list_images(self, remote_dir, recursive=True):
        return [("a.jpg", 10)]
    def close(self):
        self.closed = True

QSettings().remove(SETTINGS_KEY)
dialog = SSHImportDialog()
dialog.host_combo.setEditText("good.example")
dialog.port_spin.setValue(2222)
dialog.user_edit.setText("dana")
dialog.password_edit.setText("goodpass")
dialog.dir_edit.setText("/data")
dialog._make_client = lambda: _FakeDialogClient(fail=False)
dialog.testConnection()
check("a successful test saves the credentials",
      (find_connection("good.example", username="dana") or {}).get("password")
      == "goodpass",
      saved_connections())
check("a successful connection adds the server to the history dropdown",
      dialog.host_combo.itemText(0) == "dana@good.example:2222"
      and dialog.host_combo.itemData(0)["host"] == "good.example",
      [dialog.host_combo.itemText(i)
       for i in range(dialog.host_combo.count())])
dialog.close()

dialog = SSHImportDialog()
dialog.host_combo.setEditText("bad.example")
dialog.port_spin.setValue(22)
dialog.user_edit.setText("eve")
dialog.password_edit.setText("wrongpass")
dialog.dir_edit.setText("/data")
dialog._make_client = lambda: _FakeDialogClient(fail=True)
dialog.testConnection()
check("a failed connection does not save credentials",
      find_connection("bad.example") is None, saved_connections())
check("a failed connection does not add a history row",
      all(dialog.host_combo.itemData(i)["host"] != "bad.example"
          for i in range(dialog.host_combo.count())),
      [dialog.host_combo.itemText(i)
       for i in range(dialog.host_combo.count())])
dialog.close()

# A failed connection must not overwrite credentials that already worked.
save_connection("keep.example", 22, "frank", "rightpass", "")
dialog = SSHImportDialog()
dialog.host_combo.setEditText("keep.example")
dialog.user_edit.setText("frank")
dialog.password_edit.setText("wrongpass")
dialog.dir_edit.setText("/data")
dialog._make_client = lambda: _FakeDialogClient(fail=True)
dialog.testConnection()
check("a failed connection leaves the saved password intact",
      (find_connection("keep.example") or {}).get("password") == "rightpass",
      saved_connections())
dialog.close()

# Forget one server from the history.
QSettings().remove(SETTINGS_KEY)
save_connection("one.example", 22, "ann", "annpass", "")
save_connection("two.example", 22, "ben", "benpass", "")
dialog = SSHImportDialog()
dialog._forgetCurrentServer()
check("forgetting the current server removes only that entry",
      find_connection("two.example") is None
      and (find_connection("one.example") or {}).get("password") == "annpass",
      saved_connections())
check("forgetting updates the history dropdown",
      dialog.host_combo.count() == 1
      and dialog.host_combo.itemText(0) == "ann@one.example:22",
      [dialog.host_combo.itemText(i)
       for i in range(dialog.host_combo.count())])
dialog.close()

# Clear the whole history (with confirmation).
dialog = SSHImportDialog()
from PySide6.QtWidgets import QMessageBox
_original_question = QMessageBox.question
QMessageBox.question = staticmethod(
    lambda *args, **kwargs: QMessageBox.Yes
)
try:
    dialog._clearHistory()
finally:
    QMessageBox.question = _original_question
check("clearing history removes every saved server",
      saved_connections() == [], saved_connections())
check("clearing history empties the dropdown",
      dialog.host_combo.count() == 0,
      [dialog.host_combo.itemText(i)
       for i in range(dialog.host_combo.count())])
check("cleared history does not fall back to old project rows",
      find_connection("127.0.0.1") is None,
      saved_connections())
dialog.close()
QSettings().remove(SETTINGS_KEY)


# ------------------------------------------------------------- fake SFTP client
class FakeAttr:
    def __init__(self, filename, st_mode=stat.S_IFREG | 0o644, st_size=0):
        self.filename = filename
        self.st_mode = st_mode
        self.st_size = st_size


class FakeSFTP:
    def __init__(self, tree):
        self.tree = tree            # remote dir -> [FakeAttr]
        self.files = {}             # remote file -> bytes
        self.downloads = []
        self.uploads = []
        self.created = []
        self.removed = []

    def listdir_attr(self, path):
        return list(self.tree.get(path, []))

    def get(self, remote, local):
        data = self.files.get(remote)
        if data is None:
            raise IOError(f"no such file: {remote}")
        with open(local, "wb") as handle:
            handle.write(data)
        self.downloads.append(remote)

    def put(self, local, remote, callback=None):
        with open(local, "rb") as handle:
            data = handle.read()
        if callback is not None:
            callback(len(data), len(data))
        self.files[remote] = data
        self.uploads.append(remote)

    def stat(self, path):
        if path in self.tree or path in self.files:
            return object()
        raise IOError("missing")

    def mkdir(self, path):
        self.created.append(path)

    def remove(self, path):
        self.removed.append(path)

    def rename(self, src, dst):
        if src in self.files:
            self.files[dst] = self.files.pop(src)

    def close(self):
        pass


tree = {
    "/data": [FakeAttr("a.jpg"), FakeAttr("notes.txt"),
              FakeAttr("sub", stat.S_IFDIR | 0o755)],
    "/data/sub": [FakeAttr("b.png")],
}
sftp = FakeSFTP(tree)
sftp.files["/data/a.jpg"] = b"JPEG-A"
sftp.files["/data/sub/b.png"] = b"PNG-B"

client = SSHClient("h", 22, "u")
client._sftp = sftp   # bypass connect()

listed = client.list_images("/data", recursive=True)
check("list_images finds nested images only",
      sorted(listed) == sorted([("a.jpg", 0), ("sub/b.png", 0)]), listed)

local_img = TMP / "out" / "a.jpg"
check("fetch downloads file", client.fetch("/data/a.jpg", local_img)
      and local_img.read_bytes() == b"JPEG-A")

ok = client.upload(local_img, "/data/labels/a.json")
check("upload writes payload",
      ok and sftp.files.get("/data/labels/a.json") == b"JPEG-A")
check("upload creates remote labels dir", "/data/labels" in sftp.created,
      sftp.created)

# One folder listing powers the incremental skip decision.
sftp.tree["/data/labels"] = [
    FakeAttr("a.json", st_size=8), FakeAttr("nested", stat.S_IFDIR | 0o755),
]
check("list_files returns sizes and ignores directories",
      client.list_files("/data/labels") == {"a.json": 8},
      client.list_files("/data/labels"))
check("list_files on a missing dir is empty",
      client.list_files("/data/nope") == {})

# Directory creation is cached per connection: many files in one folder must
# not repeat the per-component stat for every upload.
client._known_dirs.clear()
sftp.created.clear()
for name in ("one.json", "two.json", "three.json"):
    client.upload(local_img, f"/data/batch/{name}")
check("directory is created once for a folder",
      sftp.created.count("/data/batch") == 1, sftp.created)

# Large uploads (the database snapshot) report byte progress.
byte_events = []
check("upload forwards byte progress",
      client.upload(local_img, "/data/progress.json",
                    callback=lambda done, total:
                    byte_events.append((done, total)))
      and byte_events and byte_events[-1][0] == byte_events[-1][1],
      byte_events)

client._sftp = sftp
check("list ignores non-images", all(p.endswith((".jpg", ".png")) for p, _ in listed))

# ---------------------------------------------------------- upload_tree
staging = TMP / "staging"
(staging / "yolo" / "labels" / "train").mkdir(parents=True, exist_ok=True)
(staging / "yolo" / "images" / "train").mkdir(parents=True, exist_ok=True)
(staging / "yolo" / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.2")
(staging / "yolo" / "images" / "train" / "a.png").write_bytes(b"PNG")
(staging / "yolo" / "data.yaml").write_text("path: /srv\n")

progress_events = []
uploaded = client.upload_tree(
    staging, "/srv/export", progress_callback=lambda p, m: progress_events.append(p)
)
check("upload_tree uploads every file", uploaded == 3, uploaded)
check("upload_tree preserves nested paths",
      sftp.files.get("/srv/export/yolo/labels/train/a.txt") == b"0 0.5 0.5 0.2 0.2",
      sorted(k for k in sftp.files if k.startswith("/srv/export")))
check("upload_tree creates nested remote dirs",
      "/srv/export/yolo/labels/train" in sftp.created, sftp.created)
check("upload_tree reports progress",
      bool(progress_events) and progress_events[-1] == 100, progress_events)
check("upload_tree empty dir uploads nothing",
      client.upload_tree(TMP / "empty_none", "/srv/none") == 0)


# --------------------------------------------------- window: fetch on demand
import annotation_engine.ui.main_window as mw

mw.MainWindow.showWelcomeDialog = lambda self: None
mw.MainWindow._prewarmAutoAnnotate = lambda self: None

_messages = []


def _record(kind):
    def handler(parent, title, text, *a, **k):
        _messages.append((kind, text))
        return 0
    return handler


mw.QMessageBox.warning = staticmethod(_record("warning"))
mw.QMessageBox.critical = staticmethod(_record("critical"))
mw.QMessageBox.information = staticmethod(_record("info"))

window = mw.MainWindow()
window.current_project_id = pid

fetches = []


class FakeRemoteClient:
    def fetch(self, remote_path, local_path):
        fetches.append(remote_path)
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        Path(local_path).write_bytes(b"CACHED")
        return True

    def list_files(self, remote_dir):
        prefix = remote_dir.rstrip("/") + "/"
        return {
            path[len(prefix):]: len(data)
            for path, data in sftp.files.items()
            if path.startswith(prefix) and "/" not in path[len(prefix):]
        }

    def upload(self, local_path, remote_path, callback=None):
        data = Path(local_path).read_bytes()
        if callback is not None:
            callback(len(data), len(data))
        sftp.files[remote_path] = data
        sftp.uploads.append(remote_path)
        return True

    def close(self):
        pass


window.sshClientForProject = lambda project_id: FakeRemoteClient()
window._newSshClient = lambda project_id: FakeRemoteClient()

remote_image = dbm.get_image(img_id)
path = window.ensure_local_image(remote_image)
check("remote image fetched on demand",
      path is not None and Path(path).exists(), path)
check("fetch used remote dir", fetches == ["/data/images/sub/a.jpg"], fetches)
fetches.clear()
path2 = window.ensure_local_image(remote_image)
check("cached image is not refetched", path2 == path and fetches == [], fetches)

# Local project behaves exactly as before (no SSH involved).
local_pid = dbm.create_project("Local", TMP / "projects")
local_base = Path(dbm.get_project(local_pid)["base_path"])
(local_base / "images").mkdir(parents=True, exist_ok=True)
(local_base / "images" / "x.png").write_bytes(b"x")
local_id = dbm.add_image(local_pid, "x.png", "images/x.png", 10, 10, 1, None)
window.current_project_id = local_pid
local_path = window.ensure_local_image(dbm.get_image(local_id))
check("local project returns local path", Path(local_path).exists(), local_path)


# --------------------------------------- worker-side remote image resolution
# Auto-annotate runs resolve images on the worker thread: an unloaded remote
# image must be fetched on demand instead of relying on the grid having
# scrolled it into view.
resolve_cache = TMP / "resolve_cache"
pid_resolve = create_remote_project(
    "RemoteResolve", resolve_cache, "127.0.0.1", 22, "user", "/data/resolve"
)
r1_id = add_image(pid_resolve, "r1.jpg", "sub/r1.jpg", None, None, 5, None)
r2_id = add_image(pid_resolve, "r2.jpg", "sub/r2.jpg", None, None, 5, None)

window.current_project_id = pid_resolve
fetches.clear()
resolver = window._remoteImageResolver(pid_resolve)
r1 = dbm.get_image(r1_id)
resolved_path = resolver(r1)
check("resolver fetches an unloaded remote image",
      resolved_path is not None and Path(resolved_path).exists(),
      resolved_path)
check("resolver fetches from the remote dir",
      fetches == ["/data/resolve/sub/r1.jpg"], fetches)
fetches.clear()
again = resolver(r1)
check("resolver reuses a cached remote image",
      again == resolved_path and fetches == [], fetches)
resolver.close()


class FailingRemoteClient(FakeRemoteClient):
    def fetch(self, remote_path, local_path):
        return False


window._newSshClient = lambda project_id: FailingRemoteClient()
failing_resolver = window._remoteImageResolver(pid_resolve)
check("a failed remote fetch resolves to None",
      failing_resolver(dbm.get_image(r2_id)) is None)
failing_resolver.close()

# The shared helper resolves cached images, collects the rest, and reports
# fetch progress without raising.
window._newSshClient = lambda project_id: None
messages = []
tasks = [
    {"image_id": r1_id, "filename": "r1.jpg", "image": dbm.get_image(r1_id)},
    {"image_id": r2_id, "filename": "r2.jpg", "image": dbm.get_image(r2_id)},
]
resolved_tasks, unavailable = window._resolveJobTasks(
    tasks, pid_resolve,
    lambda percent, message: messages.append((percent, message)),
)
check("worker helper keeps the cached image",
      [task["image_id"] for task in resolved_tasks] == [r1_id],
      resolved_tasks)
check("worker helper attaches the local path",
      resolved_tasks and Path(resolved_tasks[0]["image_path"]).exists(),
      resolved_tasks)
check("worker helper collects unreadable images",
      unavailable == ["r2.jpg"], unavailable)
check("worker helper reports fetch progress",
      any("r2.jpg" in message for _, message in messages), messages)
window._newSshClient = lambda project_id: FakeRemoteClient()

# A real auto-annotate run fetches an unloaded remote image before inference.
pid_engine = create_remote_project(
    "RemoteEngine", TMP / "engine_cache", "127.0.0.1", 22, "user",
    "/data/engine",
)
e1_id = add_image(pid_engine, "e1.jpg", "sub/e1.jpg", None, None, 5, None)
add_image(pid_engine, "bad.jpg", "sub/bad.jpg", None, None, 5, None)
window.current_project_id = pid_engine
window.current_image_id = None
window.annotations_dirty = False
fetches.clear()


class SelectiveRemoteClient(FakeRemoteClient):
    def fetch(self, remote_path, local_path):
        if remote_path.endswith("bad.jpg"):
            return False
        return super().fetch(remote_path, local_path)


window._newSshClient = lambda project_id: SelectiveRemoteClient()


class FakeYoloService:
    device_description = "cpu"

    def __init__(self):
        self.paths = []

    def load(self, progress_callback=None):
        if progress_callback is not None:
            progress_callback(100, "loaded")
        return {"task": "detect", "names": {0: "x"}}

    def predict(self, image_path, labels, conf, iou,
                progress_callback=None, *, low_spec=False):
        self.paths.append(str(image_path))
        return []

    def unload(self):
        pass


fake_yolo = FakeYoloService()
window.yoloService = lambda model_path, device=None: fake_yolo
_orig_run_job = window._runBackgroundJob


def _run_now(job_type, worker, on_done, on_error, *, title):
    on_done(worker(progress_callback=lambda percent, message: None))
    return "test-job"


window._runBackgroundJob = _run_now
window.runYolo({
    "model_path": "/tmp/model.pt", "labels": ["x"],
    "scope": "all", "device": "cpu",
})
window._runBackgroundJob = _orig_run_job
check("auto-annotate fetches unloaded remote images",
      len(fake_yolo.paths) == 1 and Path(fake_yolo.paths[0]).exists(),
      fake_yolo.paths)
check("auto-annotate used the fetched remote path",
      fetches == ["/data/engine/sub/e1.jpg"], fetches)
check("an unfetchable remote image does not abort the run",
      "could not be read" in (window.status_bar.currentMessage() or "")
      and "bad.jpg" in (window.status_bar.currentMessage() or ""),
      window.status_bar.currentMessage())
from annotation_engine.services.yolo_service import yolo_engine_key
check("auto-annotate marks only processed images done",
      dbm.engine_done_ids(pid_engine, yolo_engine_key("/tmp/model.pt"))
      == {e1_id},
      dbm.engine_done_ids(pid_engine, yolo_engine_key("/tmp/model.pt")))
check("auto-annotate completed its run record",
      dbm.get_resumable_engine_run(pid_engine, "yolo") is None)
window._newSshClient = lambda project_id: FakeRemoteClient()


# ------------------------------------------- sync button visibility (SSH only)
window.loadProject(pid)
check("sync button visible for SSH project",
      window.toolbar.sync_action.isVisible(), window.toolbar.sync_action.isVisible())
window.loadProject(local_pid)
check("sync button hidden for local project",
      not window.toolbar.sync_action.isVisible())


# ------------------------------------------ non-blocking thumbnail + backfill
from annotation_engine.ui.widgets.image_grid import ImageGridModel
from PySide6.QtGui import QColor, QPixmap

window.loadProject(pid)
fetches.clear()
# A fresh, never-fetched image so the prefetch path is exercised.
uncached_id = dbm.add_image(pid, "uncached.jpg", "sub/uncached.jpg",
                            None, None, 10, None)
uncached = dbm.get_image(uncached_id)
model = ImageGridModel([uncached])
# New model instance with prefetch callback only (no blocking fetcher).
prefetch_requests = []
model.setPrefetchRequest(lambda image: prefetch_requests.append(image['id']) or True)
thumb = model.getThumbnail(uncached)
check("paint does not fetch remote image", fetches == [], fetches)
check("paint enqueues a prefetch instead", prefetch_requests == [uncached_id],
      prefetch_requests)
check("paint returns no pixmap while fetching", thumb is None)

# A completed prefetch backfills dimensions and invalidates the thumbnail.
real_pm = QPixmap(120, 90)
real_pm.fill(QColor("white"))
real_file = TMP / "real.png"
real_pm.save(str(real_file))
dbm.update_image(img_id, width=None, height=None)
window._onThumbnailReady(img_id, str(real_file), 120, 90)
refreshed = dbm.get_image(img_id)
check("prefetch backfills dimensions",
      refreshed["width"] == 120 and refreshed["height"] == 90, refreshed)


# ------------------------------------------------ overlay scaling regression
annotations = {img_id: [
    {"label": "box", "shape_type": "rectangle", "points": [[10, 10], [100, 80]]},
    {"label": "kp", "shape_type": "point", "points": [[50, 45]]},
    {"label": "obb", "shape_type": "oriented_rectangle",
     "points": [[10, 10], [100, 10], [100, 80], [10, 80]]},
]}
model.setAnnotationData(
    annotations=annotations,
    label_colors={"box": "#ff0000", "kp": "#00ff00", "obb": "#0000ff"},
    label_visibility={"box": True, "kp": True, "obb": True},
)
# Point the model at a local project so the file resolves without SSH.
model.setImages([{**dbm.get_image(img_id),
                  "project_id": local_pid,
                  "relative_path": "images/sub/a.jpg"}])
local_cache = Path(dbm.get_project(local_pid)["base_path"]) / "images"
local_cache.mkdir(parents=True, exist_ok=True)
(local_cache / "sub").mkdir(parents=True, exist_ok=True)
(local_cache / "sub" / "a.jpg").write_bytes(real_file.read_bytes())

composed = model.getOverlayThumbnail(model.images[0])
check("overlay renders with backfilled dimensions",
      composed is not None and not composed.isNull())
if composed is not None and not composed.isNull():
    img = composed.toImage()
    # The rectangle spans image coords (10,10)-(100,80) of a 120x90 image, so an
    # interior point must be tinted (this fails with the old `width or 1` bug).
    sx = composed.width() / 120.0
    sy = composed.height() / 90.0
    px, py = int(55 * sx), int(45 * sy)
    base = model.getThumbnail(model.images[0])
    base_color = base.toImage().pixelColor(px, py)
    over_color = img.pixelColor(px, py)
    check("overlay lands inside the thumbnail", over_color != base_color,
          (base_color.getRgb(), over_color.getRgb()))


# ------------------------------------------------------- sync to server
window.current_project_id = pid
window.annotations_dirty = False
# The prefetcher would write image metadata into the database mid-test and
# make the "unchanged" assertions flaky.
window._stopPrefetcher()
labels_dir = cache / "labels"
labels_dir.mkdir(parents=True, exist_ok=True)
(labels_dir / "a.json").write_text('{"shapes": []}')
(cache / ".sync_manifest.json").unlink(missing_ok=True)
dbm.save_annotation(img_id, {"version": "5.4.1", "flags": {}, "shapes": [],
                             "imagePath": "../images/sub/a.jpg",
                             "imageData": None, "imageHeight": 1, "imageWidth": 1})
sftp.uploads.clear()
sftp.files.pop("/data/images/annotation_engine.db", None)

progress_events = []
window.job_queue.jobProgress.connect(
    lambda job_id, percent, message: progress_events.append((percent, message))
)

started_at = time.perf_counter()
window.syncToServer()
check("sync returns without waiting for the transfer",
      time.perf_counter() - started_at < 0.5,
      time.perf_counter() - started_at)
check("sync runs as a background job", window._sync_job is not None)
check("sync opens a progress dialog", window._sync_progress is not None)
wait_until(lambda: window._sync_job is None)

check("sync uploads label file",
      any(u.endswith("labels/a.json") for u in sftp.uploads), sftp.uploads)
check("sync uploads db snapshot",
      any(u.endswith("annotation_engine.db") for u in sftp.uploads), sftp.uploads)
check("db snapshot is a sqlite file",
      sftp.files.get("/data/images/annotation_engine.db", b"")[:6] == b"SQLite")
check("sync reports progress", bool(progress_events), progress_events)
check("sync progress ends at 100",
      progress_events and progress_events[-1][0] == 100, progress_events[-1:])
check("sync closes its progress dialog", window._sync_progress is None)
check("sync writes a manifest",
      (cache / ".sync_manifest.json").exists())

# Second run with no edits: nothing moves.
sftp.uploads.clear()
progress_events.clear()
window.syncToServer()
wait_until(lambda: window._sync_job is None)
check("unchanged project uploads nothing", sftp.uploads == [], sftp.uploads)
check("unchanged sync says everything is up to date",
      "up to date" in (window.status_bar.currentMessage() or "").lower(),
      window.status_bar.currentMessage())

# A new label file is uploaded, but the untouched database is not.
(labels_dir / "a.json").write_text('{"shapes": [{"label": "wheel"}]}')
sftp.uploads.clear()
window.syncToServer()
wait_until(lambda: window._sync_job is None)
check("changed label file is re-uploaded",
      any(u.endswith("labels/a.json") for u in sftp.uploads), sftp.uploads)
check("unchanged database snapshot is skipped",
      not any(u.endswith("annotation_engine.db") for u in sftp.uploads),
      sftp.uploads)

# The dialog only appears for a database that actually changed.
sftp.uploads.clear()
dbm.save_annotation(img_id, {"version": "5.4.1", "flags": {}, "shapes": [
    {"label": "wheel", "shape_type": "rectangle",
     "points": [[1, 1], [2, 2]]}],
    "imagePath": "../images/sub/a.jpg",
    "imageData": None, "imageHeight": 1, "imageWidth": 1})
window.syncToServer()
wait_until(lambda: window._sync_job is None)
check("changed database is uploaded",
      any(u.endswith("annotation_engine.db") for u in sftp.uploads), sftp.uploads)

# ------------------------------------------------- database snapshot safety
# The snapshot used to run without a read transaction, so a write landing
# mid-copy made SQLite restart it; the job could then never finish and the
# process would not exit. It must also notice a cancel between chunks.
import threading

from annotation_engine.services.ssh_sync import _create_snapshot

snap_src = TMP / "snap_src.db"
snap_conn = sqlite3.connect(snap_src)
snap_conn.execute("PRAGMA journal_mode=WAL")
snap_conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v BLOB)")
snap_conn.executemany("INSERT INTO t (v) VALUES (?)", [(b"x" * 4000,)] * 800)
snap_conn.commit()
snap_conn.close()

stop_writes = threading.Event()


def _hammer():
    writer = sqlite3.connect(snap_src, timeout=30)
    while not stop_writes.is_set():
        writer.execute("UPDATE t SET v=? WHERE id=?", (b"y" * 4000, 1))
        writer.commit()
    writer.close()


writer_thread = threading.Thread(target=_hammer, daemon=True)
writer_thread.start()
snap_start = time.monotonic()
snap_size = _create_snapshot(snap_src, TMP / "snap_copy.db")
snap_elapsed = time.monotonic() - snap_start
stop_writes.set()
writer_thread.join(5)

check("the snapshot finishes while the database is being written",
      snap_elapsed < 20, f"{snap_elapsed:.1f}s")
check("the snapshot is a complete copy", snap_size > 0)
snap_check = sqlite3.connect(TMP / "snap_copy.db")
check("the snapshot copy is valid",
      snap_check.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
check("the snapshot contains every row",
      snap_check.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 800)
snap_check.close()


def _cancel_step(_remaining, _total):
    raise InterruptedError("cancelled")


try:
    _create_snapshot(snap_src, TMP / "snap_cancel.db", on_step=_cancel_step)
    cancelled_snapshot = False
except InterruptedError:
    cancelled_snapshot = True
check("cancelling a snapshot stops it", cancelled_snapshot)

# Cancelling a long transfer stops the job without an error dialog.
class SlowSyncClient(FakeRemoteClient):
    def upload(self, local_path, remote_path, callback=None):
        time.sleep(0.25)
        return super().upload(local_path, remote_path, callback)


window._newSshClient = lambda project_id: SlowSyncClient()
(labels_dir / "slow.json").write_text('{"shapes": []}')
sftp.uploads.clear()
_messages.clear()
window.syncToServer()
wait(60)
check("sync job is running before cancel", window._sync_job is not None)
window.job_queue.cancel_job(window._sync_job)
wait_until(lambda: window._sync_job is None, timeout=10)
check("cancelled sync reports no error dialog",
      not any(kind == "critical" for kind, _ in _messages), _messages)
check("cancelled sync is reported",
      "cancel" in (window.status_bar.currentMessage() or "").lower(),
      window.status_bar.currentMessage())
window._newSshClient = lambda project_id: FakeRemoteClient()

# Local project reports it is not remote instead of uploading.
window.current_project_id = local_pid
_messages.clear()
window.syncToServer()
check("sync on local project is rejected", bool(_messages), _messages)

# ------------------------------------ SSH import + auto-annotate grid refresh
# Regression: a project imported over SSH starts with unknown dimensions and
# no annotations. After auto-annotate finishes, the empty-project banner must
# hide and the grid rows must pick up the new dimensions/annotated flag without
# reloading the project.
import annotation_engine.ui.main_window_mixins.auto_annotate as mw_auto

refresh_png = TMP / "refresh.png"
_pm = QPixmap(320, 240)
_pm.fill(QColor("white"))
_pm.save(str(refresh_png))
refresh_bytes = refresh_png.read_bytes()

refresh_cache = TMP / "refresh_cache"
pid_refresh = create_remote_project(
    "RemoteRefresh", refresh_cache, "127.0.0.1", 22, "user",
    "/data/refresh",
)
f1_id = add_image(pid_refresh, "f1.png", "sub/f1.png", None, None, 10, None)
f2_id = add_image(pid_refresh, "f2.png", "sub/f2.png", None, None, 10, None)


class PngRemoteClient(FakeRemoteClient):
    def fetch(self, remote_path, local_path):
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        Path(local_path).write_bytes(refresh_bytes)
        return True


window._newSshClient = lambda project_id: PngRemoteClient()
window.sshClientForProject = lambda project_id: PngRemoteClient()
window.current_image_id = None
window.loadProject(pid_refresh)
app.processEvents()
check("fresh SSH project shows the empty-project banner",
      not window.empty_project_banner.isHidden())
grid_model = window.sidebar.image_grid.model
check("SSH rows start without dimensions or annotated flag",
      all(not row.get("width") and not row.get("has_annotation")
          for row in grid_model.images), grid_model.images)


class RefreshDinoService:
    device_description = "CPU"

    def __init__(self):
        self.paths = []

    def detect(self, image_path, prompts, threshold=0.3,
               progress_callback=None):
        self.paths.append(str(image_path))
        return [{"label": "cat", "score": 0.9, "box": [10, 10, 100, 80]}]


refresh_dino = RefreshDinoService()
_orig_service = window.localGroundingDinoService
_orig_low = mw_auto.is_low_spec
window.localGroundingDinoService = (
    lambda device, low_spec=False: refresh_dino
)
mw_auto.is_low_spec = lambda: False
window._runBackgroundJob = _run_now
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "all",
    "device": "cpu", "low_spec": False,
})
window._runBackgroundJob = _orig_run_job
window.localGroundingDinoService = _orig_service
mw_auto.is_low_spec = _orig_low
app.processEvents()

check("auto-annotate over SSH processed every image",
      len(refresh_dino.paths) == 2, refresh_dino.paths)
check("empty-project banner hides once annotations exist",
      window.empty_project_banner.isHidden())
check("grid rows pick up backfilled dimensions in place",
      [row.get("width") for row in grid_model.images] == [320, 320]
      and [row.get("height") for row in grid_model.images] == [240, 240],
      grid_model.images)
check("grid rows pick up the annotated flag in place",
      [row.get("has_annotation") for row in grid_model.images] == [1, 1],
      grid_model.images)
check("grid annotations refreshed without reloading the project",
      bool(grid_model.annotations.get(f1_id))
      and bool(grid_model.annotations.get(f2_id)),
      grid_model.annotations)
check("grid no longer holds stale thumbnail failures",
      not (grid_model._thumb_failures & {f1_id, f2_id}),
      grid_model._thumb_failures)

# A normal prefetch also pushes backfilled dimensions into the grid row.
dbm.update_image(f1_id, width=None, height=None)
grid_model.images[0]["width"] = None
grid_model.images[0]["height"] = None
window._onThumbnailReady(f1_id, str(refresh_png), 320, 240)
check("prefetch updates grid row dimensions in place",
      grid_model.images[0].get("width") == 320
      and grid_model.images[0].get("height") == 240,
      grid_model.images[0])
window._newSshClient = lambda project_id: FakeRemoteClient()
window.sshClientForProject = lambda project_id: FakeRemoteClient()

# --------------------------- SSH unannotated scope reads saved shapes
# Both images were processed by the run above (engine_done has both), but
# deleting one image's shapes must make it unannotated again immediately.
dbm.delete_annotation(f2_id)
check("SSH checkpoints still mark both images done",
      dbm.engine_done_ids(pid_refresh, "grounding_dino")
      == {f1_id, f2_id},
      dbm.engine_done_ids(pid_refresh, "grounding_dino"))
check("SSH unannotated scope reads saved shapes, not checkpoints",
      window._resolveScopeImageIds(
          "unannotated", engine="grounding_dino"
      ) == [f2_id],
      window._resolveScopeImageIds(
          "unannotated", engine="grounding_dino"
      ))

from annotation_engine.services.device import HardwareProfile
from annotation_engine.ui.dialogs.auto_annotate import AutoAnnotateDialog
import annotation_engine.ui.dialogs.auto_annotate.grounding_dino_tab as gdino_tab_mod
import annotation_engine.ui.dialogs.auto_annotate.performance as perf_mod

_real_gdino_profile = gdino_tab_mod.detect_hardware_profile
_real_gdino_low = gdino_tab_mod.is_low_spec
_real_perf_profile = perf_mod.detect_hardware_profile
_real_perf_low = perf_mod.is_low_spec
gdino_tab_mod.detect_hardware_profile = lambda: HardwareProfile(
    True, False, 6.0, 16.0, 8,
)
gdino_tab_mod.is_low_spec = lambda profile=None: False
perf_mod.detect_hardware_profile = lambda: HardwareProfile(
    True, False, 6.0, 16.0, 8,
)
perf_mod.is_low_spec = lambda profile=None: False
try:
    ssh_dialog = AutoAnnotateDialog(project_id=pid_refresh)
    app.processEvents()
    ssh_gdino_idx = ssh_dialog.gdino_scope.findData("unannotated")
    ssh_yolo_idx = ssh_dialog.yolo_scope.findData("unannotated")
    check("SSH Grounding DINO count reads saved shapes",
          ssh_dialog.gdino_scope.itemText(ssh_gdino_idx)
          == "Unannotated images (1)",
          ssh_dialog.gdino_scope.itemText(ssh_gdino_idx))
    check("SSH YOLO count reads saved shapes",
          ssh_dialog.yolo_scope.itemText(ssh_yolo_idx)
          == "Unannotated images (1)",
          ssh_dialog.yolo_scope.itemText(ssh_yolo_idx))
    dbm.save_annotation(f1_id, {"shapes": []})
    ssh_dialog.updateScopeCounts()
    check("SSH unannotated count refreshes after shape removal",
          ssh_dialog.gdino_scope.itemText(ssh_gdino_idx)
          == "Unannotated images (2)"
          and ssh_dialog.yolo_scope.itemText(ssh_yolo_idx)
          == "Unannotated images (2)",
          (ssh_dialog.gdino_scope.itemText(ssh_gdino_idx),
           ssh_dialog.yolo_scope.itemText(ssh_yolo_idx)))
    ssh_dialog.close()
finally:
    gdino_tab_mod.detect_hardware_profile = _real_gdino_profile
    gdino_tab_mod.is_low_spec = _real_gdino_low
    perf_mod.detect_hardware_profile = _real_perf_profile
    perf_mod.is_low_spec = _real_perf_low

window.annotations_dirty = False
window.close()

print()
if failures:
    print(f"FINAL_SSH_FAILED: {failures}")
    sys.exit(1)
print("FINAL_SSH_OK")