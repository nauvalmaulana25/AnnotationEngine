"""Headless smoke test for database-backed storage (the Backup toggle).

The feature adds a second place images can live:

* ``images.storage = 'file'`` - the historical layout, bytes in
  ``<project>/images``;
* ``images.storage = 'db'``   - bytes in ``image_blobs``, nothing in the folder.

The risky operations are the two moves (folder -> database and back) because
they delete files. This test drives them repeatedly and injects failures at
each step to prove the invariant:

    the database always holds the bytes before the folder stops holding them

so no image is ever lost, even if the process dies mid-move.
"""
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TMP = Path(tempfile.mkdtemp(prefix="ae_storage_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
config.DB_IMAGE_CACHE_DIR = TMP / "db_image_cache"
config.DB_IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
config.THUMBNAIL_CACHE_DIR = TMP / "thumbs"

import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import QSettings

app = QApplication([])
app.setOrganizationName("AnnotationEngineStorageTest")
app.setApplicationName("AnnotationEngineStorageTest")
QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(TMP))

failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_png(path: Path, colour: str = "#3b82f6", size=(48, 32)):
    from PySide6.QtGui import QColor, QPixmap
    path.parent.mkdir(parents=True, exist_ok=True)
    pixmap = QPixmap(*size)
    pixmap.fill(QColor(colour))
    pixmap.save(str(path))
    return path


def annotation_hash(project_id: int) -> dict:
    """Hash every saved annotation so a move can be proven not to touch them."""
    db = dbm.get_database()
    rows = db.fetch_all(
        """SELECT a.image_id, a.data FROM annotations a
           JOIN images i ON i.id = a.image_id WHERE i.project_id = ?""",
        (project_id,),
    )
    return {
        int(row['image_id']): hashlib.sha256(row['data'].encode()).hexdigest()
        for row in rows
    }


# ----------------------------------------------------------------------
# Schema migration
# ----------------------------------------------------------------------
check("image_blobs table exists",
      dbm.get_database().fetch_one(
          "SELECT name FROM sqlite_master WHERE type='table' AND name='image_blobs'"
      ) is not None)

old_db = TMP / "old.db"
conn = sqlite3.connect(old_db)
conn.executescript("""
CREATE TABLE projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
    description TEXT, base_path TEXT NOT NULL, created_at TIMESTAMP,
    updated_at TIMESTAMP
);
CREATE TABLE images (
    id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER NOT NULL,
    filename TEXT NOT NULL, relative_path TEXT NOT NULL,
    width INTEGER, height INTEGER, file_size INTEGER, imported_at TIMESTAMP,
    split TEXT DEFAULT 'train', has_annotation BOOLEAN DEFAULT 0,
    UNIQUE(project_id, relative_path)
);
INSERT INTO projects (name, base_path) VALUES ('old', '/tmp/old');
INSERT INTO images (project_id, filename, relative_path) VALUES (1, 'a.png', 'images/a.png');
""")
conn.commit()
conn.close()

old = dbm.Database(old_db)
project_columns = {
    row['name'] for row in old.fetch_all("PRAGMA table_info(projects)")
}
image_columns = {row['name'] for row in old.fetch_all("PRAGMA table_info(images)")}
check("migration adds backup_enabled", "backup_enabled" in project_columns)
check("migration adds storage", "storage" in image_columns)
check("an existing project keeps backup on",
      old.fetch_one("SELECT backup_enabled FROM projects WHERE id = 1")[0] == 1)
check("an existing image stays file-backed",
      old.fetch_one("SELECT storage FROM images WHERE id = 1")[0] == "file")
check("the old database is still readable",
      old.fetch_one("PRAGMA integrity_check")[0] == "ok")


# ----------------------------------------------------------------------
# Import dialog: the checkbox mirrors the project choice
# ----------------------------------------------------------------------
from annotation_engine.ui.dialogs.import_images import ImportImagesDialog
from annotation_engine.ui.dialogs.import_labels import ImportLabelsDialog

pid = dbm.create_project("Storage", TMP / "projects")
project = dbm.get_project(pid)
base = Path(project['base_path'])
images_dir = base / "images"
labels_dir = base / "labels"

# ----------------------------------------------------------------------
# Create dialog: the backup question is asked once, defaulting to on
# ----------------------------------------------------------------------
from annotation_engine.ui.dialogs.project_dialog import ProjectDialog
from annotation_engine.config import ICONS_DIR
from PySide6.QtCore import QFile
import annotation_engine.resources.icons_rc  # noqa: F401  (resource paths)

create_dialog = ProjectDialog(mode="create")
check("the create dialog asks about backup",
      hasattr(create_dialog, "backup_check"))
check("the backup question is checked by default",
      create_dialog.backup_check.isChecked())
check("backupEnabled reports the default", create_dialog.backupEnabled() is True)
create_dialog.backup_check.setChecked(False)
check("backupEnabled follows the checkbox",
      create_dialog.backupEnabled() is False)
check("the backup question is shown when creating",
      not create_dialog.backup_check.isHidden())
edit_dialog = ProjectDialog(mode="edit")
check("the backup question is hidden when editing",
      edit_dialog.backup_check.isHidden())

# The choice is written with the project row, not applied afterwards.
off_pid = dbm.create_project("NoBackup", TMP / "projects",
                             backup_enabled=False)
check("creating with backup off stores the choice",
      dbm.get_project_backup(off_pid) is False)
check("creating with backup off still makes the exports folder",
      (Path(dbm.get_project(off_pid)['base_path']) / "exports").is_dir())
check("creating without the argument keeps backup on",
      dbm.get_project_backup(pid) is True)

# ----------------------------------------------------------------------
# Backup icon: an archive glyph, not the database cylinder
# ----------------------------------------------------------------------
check("the backup icon exists", (ICONS_DIR / "archive.svg").exists())
check("the old database icon is gone",
      not (ICONS_DIR / "database.svg").exists())
check("the backup icon is packaged",
      QFile(":/icons/archive.svg").exists())


dlg = ImportImagesDialog(project_id=pid)
check("import images offers a backup checkbox", hasattr(dlg, "backup_check"))
check("the checkbox defaults to the project setting (on)",
      dlg.backup_check.isChecked())
check("the split combo is unchanged",
      [dlg.split_combo.itemData(i) for i in range(dlg.split_combo.count())]
      == [None, "train", "val", "test"])
dlg.close()

dlg = ImportLabelsDialog(project_id=pid)
check("import labels offers a backup checkbox", hasattr(dlg, "backup_check"))
check("label import defaults to the project setting (on)",
      dlg.backup_check.isChecked())
dlg.close()

dbm.set_project_backup(pid, False)
check("the project flag round-trips", dbm.get_project_backup(pid) is False)
dlg = ImportImagesDialog(project_id=pid)
check("the checkbox follows a project with backup off",
      not dlg.backup_check.isChecked())
dlg.close()
dbm.set_project_backup(pid, True)


# ----------------------------------------------------------------------
# Import with backup on, then off
# ----------------------------------------------------------------------
QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.Ok)
QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.Ok)

source = TMP / "source"
a_path = write_png(source / "a.png", "#3b82f6")
b_path = write_png(source / "b.png", "#ef4444")

dlg = ImportImagesDialog(project_id=pid)
dlg.selected_files = [str(a_path), str(b_path)]
dlg.backup_check.setChecked(True)
dlg.doImport()
check("backup on copies the file", (images_dir / "a.png").is_file())
a_image = next(
    img for img in dbm.get_project_images(pid) if img['filename'] == 'a.png'
)
check("backup on records storage='file'", a_image['storage'] == 'file',
      a_image['storage'])
check("backup on leaves no blob", dbm.get_image_blob(a_image['id']) is None)
original_a = digest(images_dir / "a.png")

# Same filenames again, this time without copying.
dlg = ImportImagesDialog(project_id=pid)
dlg.selected_files = [str(a_path), str(b_path)]
dlg.backup_check.setChecked(False)
dlg.doImport()

db_images = [img for img in dbm.get_project_images(pid) if img['storage'] == 'db']
check("backup off stores the bytes in the database", len(db_images) == 2,
      len(db_images))
check("backup off writes no file",
      not (images_dir / "a_1.png").exists() and not (images_dir / "b_1.png").exists())
check("a repeated filename is deduplicated, not dropped",
      len({img['relative_path'] for img in dbm.get_project_images(pid)}) == 4,
      [img['relative_path'] for img in dbm.get_project_images(pid)])
check("the stored blob matches the source bytes",
      dbm.get_image_blob(db_images[0]['id']) == a_path.read_bytes()
      or dbm.get_image_blob(db_images[1]['id']) == a_path.read_bytes())

# A database image needs no file for a thumbnail or a resolver path.
from annotation_engine.core.image_store import (
    cache_path_for, is_db_image, purge_cache, read_image_bytes,
    resolve_image_path,
)
from annotation_engine.ui.widgets.image_grid import ImageGridModel

db_image = db_images[0]
check("is_db_image recognises the row", is_db_image(db_image))
check("read_image_bytes works without a file",
      read_image_bytes(db_image, project) == a_path.read_bytes())
resolved = resolve_image_path(db_image, project)
check("resolve_image_path materialises a file", resolved and Path(resolved).is_file())
check("the materialised copy matches the blob",
      digest(Path(resolved)) == hashlib.sha256(a_path.read_bytes()).hexdigest())
check("the materialised copy lives outside the project",
      Path(resolved).parent == cache_path_for(db_image).parent
      and base not in Path(resolved).parents)

model = ImageGridModel([db_image])
thumb = model.getThumbnail(db_image)
check("the grid builds a thumbnail from the blob",
      thumb is not None and not thumb.isNull())

# Labels: import with and without the mirror.
labels_payload = {
    "version": "5.4.1", "flags": {},
    "shapes": [{"label": "car", "shape_type": "rectangle",
                "points": [[2, 2], [20, 20]], "flags": {}, "group_id": None,
                "description": "", "mask": None}],
    "imagePath": "a.png", "imageData": None,
    "imageHeight": 32, "imageWidth": 48,
}
label_src = TMP / "label_src"
label_src.mkdir(parents=True, exist_ok=True)
(label_src / "a.json").write_text(json.dumps(labels_payload))

dlg = ImportLabelsDialog(project_id=pid)
dlg.selected_files = [str(label_src / "a.json")]
dlg.backup_check.setChecked(True)
dlg.doImport()
check("label import writes the mirror when backup is on",
      (labels_dir / "a.json").is_file())

# Change the annotation so the next import is not a no-op.
dbm.save_annotation(a_image['id'], {**labels_payload,
                                   "shapes": labels_payload["shapes"] + [
                                       {"label": "person", "shape_type": "rectangle",
                                        "points": [[1, 1], [9, 9]], "flags": {},
                                        "group_id": None, "description": "",
                                        "mask": None}]})
before_labels = annotation_hash(pid)

# Remove the mirror first, so "off" is proven not to recreate it.
(labels_dir / "a.json").unlink()
dlg = ImportLabelsDialog(project_id=pid)
dlg.selected_files = [str(label_src / "a.json")]
dlg.backup_check.setChecked(False)
dlg.overwrite_check.setChecked(True)
dlg.doImport()
check("label import skips the mirror when backup is off",
      not (labels_dir / "a.json").exists())
check("annotations survive a label import either way",
      set(annotation_hash(pid)) == set(before_labels))

# ----------------------------------------------------------------------
# Toggle off: folder -> database
# ----------------------------------------------------------------------
from annotation_engine.core.backup_sync import (
    apply_backup_mode, disable_backup, enable_backup, reconcile,
)

# Give every image an annotation so the move has labels to handle.
for image in dbm.get_project_images(pid):
    dbm.save_annotation(image['id'], {
        **labels_payload, "imagePath": image['filename'],
        "shapes": labels_payload["shapes"],
    })
    dbm.update_image(image['id'], has_annotation=1)
# Re-create the mirror files that a backup-on project would have.
dbm.set_project_backup(pid, True)
enable_backup(pid)
mirrors_before = {p.name for p in labels_dir.glob("*.json")}
check("enabling backup writes a mirror per annotated image",
      len(mirrors_before) == len(dbm.get_project_images(pid)),
      (len(mirrors_before), len(dbm.get_project_images(pid))))

hashes_before = annotation_hash(pid)
file_images = [img for img in dbm.get_project_images(pid)
               if (img.get('storage') or 'file') == 'file']
check("some images are still file-backed before the toggle", bool(file_images))

summary = disable_backup(pid)
check("disable reports every file-backed image",
      summary.moved == len(file_images), (summary.moved, len(file_images)))
check("disable leaves no errors", not summary.errors, summary.errors[:3])
check("disable removed the image files",
      not any((base / img['relative_path']).exists() for img in file_images))
check("disable stored a blob for each",
      all(dbm.get_image_blob(img['id']) is not None for img in file_images))
check("disable set storage='db'",
      all(img['storage'] == 'db' for img in dbm.get_project_images(pid)))
check("disable removed the label mirrors", not list(labels_dir.glob('*.json')))
check("disable did not touch annotations", annotation_hash(pid) == hashes_before)
check("integrity is intact after disable",
      dbm.get_database().fetch_one("PRAGMA integrity_check")[0] == "ok")

# Every image still opens after the move.
from PySide6.QtGui import QPixmap
readable = 0
for image in dbm.get_project_images(pid):
    path = resolve_image_path(image, dbm.get_project(pid))
    if path and Path(path).is_file() and not QPixmap(path).isNull():
        readable += 1
check("every image still decodes after moving into the database",
      readable == len(dbm.get_project_images(pid)),
      (readable, len(dbm.get_project_images(pid))))

# Running it again must change nothing.
again = disable_backup(pid)
check("disable is idempotent", again.moved == 0 and not again.errors,
      (again.moved, again.errors[:2]))

# ----------------------------------------------------------------------
# Toggle on: database -> folder
# ----------------------------------------------------------------------
blob_ids = {img['id'] for img in dbm.get_project_images(pid)}
summary = enable_backup(pid)
check("enable restores every image", summary.moved == len(blob_ids),
      (summary.moved, len(blob_ids)))
check("enable leaves no errors", not summary.errors, summary.errors[:3])
check("enable wrote the files back",
      all((base / img['relative_path']).is_file()
          for img in dbm.get_project_images(pid)))
check("enable set storage='file'",
      all(img['storage'] == 'file' for img in dbm.get_project_images(pid)))
check("enable dropped every blob",
      all(dbm.get_image_blob(img['id']) is None
          for img in dbm.get_project_images(pid)))
check("the restored file is byte-identical",
      digest(images_dir / "a.png") == original_a)
check("enable rewrote the label mirrors", bool(list(labels_dir.glob('*.json'))))
check("enable did not touch annotations", annotation_hash(pid) == hashes_before)

again = enable_backup(pid)
check("enable is idempotent", again.moved == 0 and not again.errors,
      (again.moved, again.errors[:2]))

# ----------------------------------------------------------------------
# Space reclamation
# ----------------------------------------------------------------------
from annotation_engine.core.backup_sync import reclaim_space

check("reclaim is skipped when little space is free",
      reclaim_space(threshold=0.99) is False)
check("reclaim runs when forced",
      reclaim_space(threshold=0.0) is True)
check("integrity survives a vacuum",
      dbm.get_database().fetch_one("PRAGMA integrity_check")[0] == "ok")
check("the vacuum kept every row",
      len(dbm.get_project_images(pid)) >= 4)

# ----------------------------------------------------------------------
# Failure injection: the invariant that no image is lost
# ----------------------------------------------------------------------
real_unlink = Path.unlink


def failing_unlink(self, *args, **kwargs):
    if images_dir in self.parents:
        raise OSError("simulated disk error")
    return real_unlink(self, *args, **kwargs)


Path.unlink = failing_unlink
try:
    broken = disable_backup(pid)
finally:
    Path.unlink = real_unlink

check("a failed unlink is reported", bool(broken.errors), broken.errors[:2])
check("a failed unlink keeps the file",
      all((base / img['relative_path']).is_file()
          for img in dbm.get_project_images(pid)))
check("a failed unlink still stored the bytes",
      all(dbm.get_image_blob(img['id']) is not None
          for img in dbm.get_project_images(pid)))
check("a failed unlink leaves the image readable",
      all(read_image_bytes(img, dbm.get_project(pid)) for img in dbm.get_project_images(pid)))
check("integrity survives a failed unlink",
      dbm.get_database().fetch_one("PRAGMA integrity_check")[0] == "ok")

# Re-run now that unlink works: the leftover files are cleaned up.
recovered = disable_backup(pid)
check("a rerun cleans up the leftover files",
      not any((base / img['relative_path']).exists()
              for img in dbm.get_project_images(pid)))
check("a rerun reports no errors", not recovered.errors, recovered.errors[:2])

# A row that claims 'db' with no blob must never lose its file.
orphan = dbm.get_project_images(pid)[0]
dbm.drop_image_blob(orphan['id'])            # no stored bytes
dbm.set_image_storage(orphan['id'], 'db')    # ...but the flag says there are
orphan_path = base / orphan['relative_path']
write_png(orphan_path, "#22c55e")            # the file is the only copy
guarded = disable_backup(pid)
check("a file is kept when no blob backs it", orphan_path.is_file())
check("the keeper is reported", any("kept" in e for e in guarded.errors),
      guarded.errors[:2])
# Restore the consistent all-database state the later checks assume.
dbm.set_image_storage(orphan['id'], 'file')
disable_backup(pid)
check("the orphan moves in once the row is consistent",
      dbm.get_image(orphan['id'])['storage'] == 'db'
      and dbm.get_image_blob(orphan['id']) is not None)

# Inject a failure while writing files back: the blob must survive.
real_replace = os.replace


def failing_replace(src, dst, *args, **kwargs):
    if str(dst).startswith(str(base)):
        raise OSError("simulated write error")
    return real_replace(src, dst, *args, **kwargs)


os.replace = failing_replace
try:
    broken = enable_backup(pid)
finally:
    os.replace = real_replace

check("a failed write-back is reported", broken.failed > 0, broken.failed)
check("a failed write-back keeps the blobs",
      all(dbm.get_image_blob(img['id']) is not None
          for img in dbm.get_project_images(pid)))
check("a failed write-back keeps storage='db'",
      all(img['storage'] == 'db' for img in dbm.get_project_images(pid)))
check("a failed write-back leaves the images readable",
      all(read_image_bytes(img, dbm.get_project(pid)) for img in dbm.get_project_images(pid)))

enable_backup(pid)  # finish the restore
check("the retry restores every file",
      all((base / img['relative_path']).is_file()
          for img in dbm.get_project_images(pid)))

# ----------------------------------------------------------------------
# Reconcile repairs a row whose flag lies
# ----------------------------------------------------------------------
victim = dbm.get_project_images(pid)[0]
dbm.set_image_storage(victim['id'], 'db')  # flag says db, file is on disk
fixed = reconcile(pid)
check("reconcile flips a file back when the blob is gone",
      dbm.get_image(victim['id'])['storage'] == 'file', fixed.errors[:2])

dbm.set_image_storage(victim['id'], 'file')
real_unlink(victim_path := base / victim['relative_path'])
check("a file deleted outside the app is detected", not victim_path.exists())
repaired = reconcile(pid)
check("reconcile reports the missing image", repaired.failed == 1,
      (repaired.failed, repaired.errors[:2]))
# Put it back so later checks stay clean.
write_png(victim_path, "#3b82f6")

# ----------------------------------------------------------------------
# Repeated import + toggle loop (the scenario from the request)
# ----------------------------------------------------------------------
QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.Ok)
hashes_before_loop = annotation_hash(pid)
ok = True
detail = ""
for round_index in range(12):
    dlg = ImportImagesDialog(project_id=pid)
    dlg.selected_files = [str(a_path), str(b_path)]
    dlg.backup_check.setChecked(round_index % 2 == 0)
    dlg.doImport()
    apply_backup_mode(pid, False)
    apply_backup_mode(pid, True)
    if annotation_hash(pid) != hashes_before_loop:
        ok = False
        detail = f"annotations changed at round {round_index}"
        break

check("12 import/toggle cycles keep annotations intact", ok, detail)
check("integrity is intact after the loop",
      dbm.get_database().fetch_one("PRAGMA integrity_check")[0] == "ok")
rows = dbm.get_project_images(pid)
check("no duplicate relative_path after the loop",
      len({img['relative_path'] for img in rows}) == len(rows))
check("no image lost after the loop",
      len(rows) >= 4, len(rows))
check("every image is readable after the loop",
      all(read_image_bytes(img, dbm.get_project(pid)) for img in rows))
check("no orphan blobs after the loop",
      dbm.get_database().fetch_one(
          "SELECT COUNT(*) FROM image_blobs b "
          "LEFT JOIN images i ON i.id = b.image_id WHERE i.id IS NULL"
      )[0] == 0)
check("storage flags match reality after the loop",
      all(((img['storage'] == 'db') == (not (base / img['relative_path']).exists()))
          for img in rows),
      [(img['filename'], img['storage'], (base / img['relative_path']).exists())
       for img in rows if ((img['storage'] == 'db') == (base / img['relative_path']).exists()) is False][:3])

# ----------------------------------------------------------------------
# Export works from a database-only project
# ----------------------------------------------------------------------
from annotation_engine.services.export_service import ExportService

disable_backup(pid)
svc = ExportService(pid)
out = TMP / "export_db"
check("LabelMe export succeeds from the database",
      svc.export_labelme(out, copy_images=True))
exported = sorted(p.name for p in (out / "images").glob("*"))
check("the export copied every image from the database", bool(exported), exported)
check("the export wrote a label file per image",
      len(list((out / "labels").glob("*.json"))) == len(exported))

# ----------------------------------------------------------------------
# Deleting a project clears blobs and the materialisation cache
# ----------------------------------------------------------------------
resolve_image_path(dbm.get_project_images(pid)[0], dbm.get_project(pid))
check("the cache has content before the delete",
      any(config.DB_IMAGE_CACHE_DIR.rglob("*")))
doomed = dbm.create_project("Doomed", TMP / "projects")
dbm.add_image(doomed, "x.png", "images/x.png", 10, 10, 1, None,
              storage='db', data=a_path.read_bytes())
blobs_before = dbm.get_database().fetch_one(
    "SELECT COUNT(*) FROM image_blobs")[0]
dbm.delete_project(doomed)
blobs_after = dbm.get_database().fetch_one(
    "SELECT COUNT(*) FROM image_blobs")[0]
check("deleting a project removes its blobs", blobs_after == blobs_before - 1,
      (blobs_before, blobs_after))
check("deleting a project clears its cache",
      not (config.DB_IMAGE_CACHE_DIR / str(doomed)).exists())

# ----------------------------------------------------------------------
# Toolbar and main window wiring
# ----------------------------------------------------------------------
from annotation_engine.ui.widgets.toolbar import AnnotationToolbar

toolbar = AnnotationToolbar()
check("the toolbar has a backup action",
      getattr(toolbar, "backup_action", None) is not None)
check("the backup action is checkable", toolbar.backup_action.isCheckable())
check("backup defaults to on", toolbar.isBackupEnabled())
seen = []
toolbar.backupToggled.connect(seen.append)
toolbar.backup_action.setChecked(False)
check("toggling emits the new state", seen == [False], seen)
check("the tooltip follows the state",
      "database" in toolbar.backup_action.toolTip().lower(),
      toolbar.backup_action.toolTip())
toolbar.setBackupEnabled(True)
check("setBackupEnabled does not re-emit", seen == [False], seen)
check("setBackupEnabled updates the state", toolbar.isBackupEnabled())
toolbar.setProjectLoaded(False)
check("the toggle is disabled without a project",
      not toolbar.backup_action.isEnabled())
toolbar.setProjectLoaded(True)
toolbar.setBackupBusy(True)
check("the toggle is locked while a move runs",
      not toolbar.backup_action.isEnabled())
toolbar.setBackupBusy(False)
check("the toggle unlocks afterwards", toolbar.backup_action.isEnabled())
toolbar.deleteLater()

# The dialog checkbox must not be clipped: the form lays it out in a row.
dlg = ImportImagesDialog(project_id=pid)
dlg.show()
for _ in range(6):
    app.processEvents()
check("the backup checkbox has a visible height",
      dlg.backup_check.height() > 10, dlg.backup_check.height())
dlg.close()

# Main window: seed the toggle from the project, confirm before deleting.
import annotation_engine.ui.main_window as mw

mw.MainWindow.showWelcomeDialog = lambda self: None
dbm.set_project_backup(pid, True)
window = mw.MainWindow()
window.resize(1200, 800)
window.show()
window.loadProject(pid)
for _ in range(10):
    app.processEvents()

check("loading a project seeds the toolbar toggle",
      window.toolbar.isBackupEnabled())

# Cancelling the confirmation must leave everything untouched.
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Cancel)
before_files = {img['relative_path'] for img in dbm.get_project_images(pid)
                if (base / img['relative_path']).exists()}
window.onBackupToggled(False)
for _ in range(6):
    app.processEvents()
after_files = {img['relative_path'] for img in dbm.get_project_images(pid)
               if (base / img['relative_path']).exists()}
check("cancelling keeps the files", before_files == after_files)
check("cancelling restores the toggle", window.toolbar.isBackupEnabled())

# The real UI path: the action flips itself, then emits. Cancel must snap it
# back so the toggle never claims a mode the project is not in.
window.toolbar.backup_action.setChecked(False)
for _ in range(6):
    app.processEvents()
check("cancelling through the action snaps it back",
      window.toolbar.isBackupEnabled())
check("cancelling through the action keeps the files",
      {img['relative_path'] for img in dbm.get_project_images(pid)
       if (base / img['relative_path']).exists()} == before_files)

# Confirm, but run the job synchronously so the test can assert on it.
def run_now(job_type, worker, on_done, on_error, *, title):
    try:
        on_done(worker())
    except Exception as exc:
        on_error(str(exc))
    return "job"

window._runBackgroundJob = run_now
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.Ok)
# Open an image first, so the reload path is exercised by the move.
window.loadImage(dbm.get_project_images(pid)[0]['id'])
for _ in range(6):
    app.processEvents()
# Drive it through the action, exactly as a click does.
window.toolbar.backup_action.setChecked(False)
for _ in range(10):
    app.processEvents()

check("confirming moves the files into the database",
      not any((base / img['relative_path']).exists()
              for img in dbm.get_project_images(pid)))
check("confirming persists the flag", dbm.get_project_backup(pid) is False)
check("the toggle stays off after the move",
      not window.toolbar.isBackupEnabled())

# The stored flag must agree with the bytes on disk, without the UI setting it.
check("apply_backup_mode owns the stored flag",
      apply_backup_mode(pid, True) is not None
      and dbm.get_project_backup(pid) is True)
apply_backup_mode(pid, False)
check("the flag follows a direct call too", dbm.get_project_backup(pid) is False)
check("the open image still renders after the move",
      window.canvas.pixmap is not None and not window.canvas.pixmap.isNull())
check("the grid still shows a thumbnail",
      window.sidebar.image_grid.model.getThumbnail(
          dbm.get_project_images(pid)[0]) is not None)

# Autosave must not recreate a label mirror while backup is off.
window.current_image_id = dbm.get_project_images(pid)[0]['id']
window._writeLabelFile(dbm.get_image(window.current_image_id),
                       {"shapes": [], "imagePath": "x", "imageHeight": 1,
                        "imageWidth": 1, "imageData": None, "flags": {},
                        "version": "5.4.1"})
check("saving does not write a mirror with backup off",
      not list(labels_dir.glob('*.json')))

window.annotations_dirty = False
window.close()

# ----------------------------------------------------------------------
# Static guard: no widget bypasses the resolver for a project image
# ----------------------------------------------------------------------
UI_DIR = PROJECT_ROOT / "annotation_engine"
guard_files = {
    "ui/widgets/image_grid.py": "annotation_engine.core.image_store",
    "services/export_service.py": "annotation_engine.core.image_store",
    "services/keypoint_references.py": "annotation_engine.core.image_store",
}
# The window's image handling lives in the shell plus its behavioural mixins,
# so the guard covers that whole package rather than one file.
MAIN_WINDOW_FILES = [UI_DIR / "ui/main_window.py"] + sorted(
    (UI_DIR / "ui/main_window_mixins").glob("*.py")
)
missing = [
    name for name, symbol in guard_files.items()
    if symbol not in (UI_DIR / name).read_text()
]
if not any(
    "annotation_engine.core.image_store" in path.read_text()
    for path in MAIN_WINDOW_FILES
):
    missing.append("ui/main_window.py (or its mixins)")
check("every image consumer uses the storage resolver", not missing, missing)

# The three remaining raw joins are the SSH/file paths that must not change.
raw = "\n".join(path.read_text() for path in MAIN_WINDOW_FILES)
check("only the remote/file paths keep a raw join",
      len(re.findall(r"os\.path\.join\(project\['base_path'\]", raw)) == 3,
      len(re.findall(r"os\.path\.join\(project\['base_path'\]", raw)))

print()
if failures:
    print(f"FINAL_STORAGE_FAILED ({len(failures)}): {failures}")
    sys.exit(1)
print("FINAL_STORAGE_OK")
