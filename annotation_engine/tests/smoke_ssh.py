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

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QEventLoop, QTimer

app = QApplication([])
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

window.annotations_dirty = False
window.close()

print()
if failures:
    print(f"FINAL_SSH_FAILED: {failures}")
    sys.exit(1)
print("FINAL_SSH_OK")