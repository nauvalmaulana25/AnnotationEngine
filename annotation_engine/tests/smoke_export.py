"""Headless smoke test for export (split vs flat, OBB) and optional-split import."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_export_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtGui import QPixmap, QColor
from PySide6.QtWidgets import QApplication

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


# ------------------------------------------------------- optional split import
from annotation_engine.ui.dialogs.import_images import ImportImagesDialog

dlg = ImportImagesDialog(project_id=None)
check("import combo offers None as first option",
      dlg.split_combo.itemData(0) is None, dlg.split_combo.itemData(0))
check("import combo still offers splits",
      [dlg.split_combo.itemData(i) for i in range(dlg.split_combo.count())]
      == [None, "train", "val", "test"],
      [dlg.split_combo.itemData(i) for i in range(dlg.split_combo.count())])
dlg.close()

pid = dbm.create_project("Export", TMP / "projects")
img_id = dbm.add_image(pid, "a.png", "images/a.png", 100, 100, 0, None)
row = dbm.get_image(img_id)
check("image imported without split stores None", row["split"] is None, row["split"])

# A real image on disk, and a split for the grouped-export test.
base = Path(dbm.get_project(pid)["base_path"])
(base / "images").mkdir(parents=True, exist_ok=True)
pm = QPixmap(100, 100)
pm.fill(QColor("white"))
pm.save(str(base / "images" / "a.png"))
dbm.update_image(img_id, split="train")

dbm.save_annotation(img_id, {
    "version": "5.4.1", "flags": {}, "imagePath": "../images/a.png",
    "imageData": None, "imageHeight": 100, "imageWidth": 100,
    "shapes": [
        {"label": "box", "shape_type": "rectangle",
         "points": [[10, 10], [50, 50]], "flags": {}, "group_id": None,
         "description": "", "mask": None},
        {"label": "box", "shape_type": "oriented_rectangle",
         "points": [[16, 303], [31, 287], [4, 261], [-10, 276]],
         "flags": {}, "group_id": None, "description": "", "mask": None},
        {"label": "poly", "shape_type": "polygon",
         "points": [[0, 0], [10, 0], [10, 10]], "flags": {}, "group_id": None,
         "description": "", "mask": None},
    ],
})

from annotation_engine.services.export_service import ExportService

svc = ExportService(pid)

# ------------------------------------------------------- grouped (split) export
out_split = TMP / "out_split"
ok = svc.export_yolo(out_split, use_split=True, include_obb=True)
check("grouped export succeeds", ok)
check("grouped export writes data.yaml", (out_split / "data.yaml").exists())
check("grouped export writes labels/train",
      (out_split / "labels" / "train" / "a.txt").exists())

# ------------------------------------------------------- flat export
out_flat = TMP / "out_flat"
ok = svc.export_yolo(out_flat, use_split=False, include_obb=True)
check("flat export succeeds", ok)
check("flat export has no data.yaml", not (out_flat / "data.yaml").exists())
check("flat export writes labels directly", (out_flat / "labels" / "a.txt").exists())
check("flat export has no split subfolder",
      not (out_flat / "labels" / "train").exists())

lines = (out_flat / "labels" / "a.txt").read_text().splitlines()
check("flat export has a rectangle line",
      any(len(line.split()) == 5 for line in lines), lines)
check("flat export has a polygon (seg) line",
      any(len(line.split()) == 7 for line in lines), lines)

obb_lines = [line for line in lines if len(line.split()) == 9]
check("flat export has an oriented-box line", len(obb_lines) == 1, lines)
if obb_lines:
    tokens = obb_lines[0].split()
    check("obb line keeps raw (negative) corner",
          float(tokens[-2]) == -0.1, tokens)  # -10 / 100 = -0.1

# OBB excluded when the checkbox is off.
out_noobb = TMP / "out_noobb"
ok = svc.export_yolo(out_noobb, use_split=False, include_obb=False)
check("obb-disabled export succeeds", ok)
lines_noobb = (out_noobb / "labels" / "a.txt").read_text().splitlines()
check("obb-disabled drops oriented-box line",
      not any(len(line.split()) == 9 for line in lines_noobb), lines_noobb)


# ------------------------------------------------------- split distribution
import yaml as _yaml

pid2 = dbm.create_project("Dist", TMP / "projects")
base2 = Path(dbm.get_project(pid2)["base_path"])
(base2 / "images").mkdir(parents=True, exist_ok=True)
for i in range(10):
    p = base2 / "images" / f"{i}.png"
    pm = QPixmap(10, 10)
    pm.fill(QColor("white"))
    pm.save(str(p))
    # Imported without a split (None).
    dbm.add_image(pid2, f"{i}.png", f"images/{i}.png", 10, 10, 0, None)

svc2 = ExportService(pid2)
out_dist = TMP / "out_dist"
ok = svc2.export_yolo(
    out_dist, use_split=True,
    split_distribution={"train": 0.5, "val": 0.5, "test": 0.0},
)
check("distribution export succeeds", ok)

data = _yaml.safe_load((out_dist / "data.yaml").read_text())
check("data.yaml lists train", "train" in data, data)
check("data.yaml lists val", "val" in data, data)
check("data.yaml omits test when 0%", "test" not in data, data)

train_count = len(list((out_dist / "labels" / "train").glob("*.txt")))
val_count = len(list((out_dist / "labels" / "val").glob("*.txt")))
check("unassigned images distributed across train/val",
      train_count > 0 and val_count > 0 and train_count + val_count == 10,
      (train_count, val_count))
check("no test folder when test is 0%",
      not (out_dist / "labels" / "test").exists())

# Assignment stays deterministic across runs (same result re-exported).
ok2 = svc2.export_yolo(
    TMP / "out_dist2", use_split=True,
    split_distribution={"train": 0.5, "val": 0.5, "test": 0.0},
)
check("distribution is deterministic",
      train_count == len(list((TMP / "out_dist2" / "labels" / "train").glob("*.txt")))
      and val_count == len(list((TMP / "out_dist2" / "labels" / "val").glob("*.txt"))))


# --------------------------------------- remote images + output root override
pid3 = dbm.create_remote_project(
    "RemoteExport", TMP / "remote_cache", "127.0.0.1", 22, "u", "/data"
)
remote_base = Path(dbm.get_project(pid3)["base_path"])
remote_base.mkdir(parents=True, exist_ok=True)
missing_id = dbm.add_image(pid3, "r.png", "r.png", 10, 10, 0, "train")
dbm.save_annotation(missing_id, {
    "version": "5.4.1", "flags": {}, "imagePath": "../r.png",
    "imageData": None, "imageHeight": 10, "imageWidth": 10,
    "shapes": [{"label": "box", "shape_type": "rectangle",
                "points": [[1, 1], [9, 9]], "flags": {}, "group_id": None,
                "description": "", "mask": None}],
})

fetched = []


def _resolver(image):
    """Stand-in for the SSH on-demand fetch: writes the file and returns it."""
    target = remote_base / image["relative_path"]
    pm = QPixmap(10, 10)
    pm.fill(QColor("white"))
    pm.save(str(target))
    fetched.append(image["id"])
    return str(target)


svc3 = ExportService(pid3, image_resolver=_resolver)
out_remote = TMP / "out_remote"
ok = svc3.export_yolo(
    out_remote, use_split=True, output_root_override="/srv/dataset",
)
check("remote export succeeds via resolver", ok, ok)
check("resolver fetched the image", fetched == [missing_id], fetched)
check("remote image copied into export",
      (out_remote / "images" / "train" / "r.png").exists())

data_remote = _yaml.safe_load((out_remote / "data.yaml").read_text())
check("data.yaml path uses the remote override",
      data_remote["path"] == "/srv/dataset", data_remote["path"])

# An image that cannot be resolved is skipped, not fatal.
missing2 = dbm.add_image(pid3, "missing2.png", "missing2.png", 10, 10, 0, "train")
pid4 = dbm.create_remote_project(
    "RemoteSkip", TMP / "remote_cache2", "127.0.0.1", 22, "u", "/data2"
)
dbm.add_image(pid4, "nope.png", "nope.png", 10, 10, 0, "train")
svc4 = ExportService(pid4, image_resolver=lambda image: None)
out_skip = TMP / "out_skip"
ok = svc4.export_yolo(out_skip, use_split=True)
check("unresolvable image does not fail the export", ok, ok)
check("unresolvable image counted as skipped", svc4.skipped_images == 1,
      svc4.skipped_images)
check("skipped images are recorded with a filename",
      len(svc4.skipped) == 1 and svc4.skipped[0]["filename"] == "nope.png",
      svc4.skipped)
check("skipped records carry a reason",
      bool(svc4.skipped) and bool(svc4.skipped[0].get("reason")),
      svc4.skipped)

# A resolver that raises is a skip, not a crash, and keeps the message.
pid_err = dbm.create_remote_project(
    "RemoteErr", TMP / "remote_err", "127.0.0.1", 22, "u", "/data_err"
)
dbm.add_image(pid_err, "x.png", "x.png", 10, 10, 0, "train")


def _raising_resolver(image):
    raise RuntimeError("ssh exploded")


svc_err = ExportService(pid_err, image_resolver=_raising_resolver)
ok_err = svc_err.export_yolo(TMP / "out_err", use_split=True)
check("resolver exception does not abort the export", ok_err, ok_err)
check("resolver exception is recorded as a skip",
      len(svc_err.skipped) == 1
      and "ssh exploded" in (svc_err.skipped[0].get("reason") or ""),
      svc_err.skipped)

# A database image whose blob is gone resolves to (None, reason).
pid_db = dbm.create_project("DbMissing", TMP / "projects")
db_image_id = dbm.add_image(
    pid_db, "blobless.png", "images/blobless.png", 10, 10, 0, "train",
    storage="db", data=b"\x89PNG\r\n\x1a\n",
)
dbm.get_database().execute(
    "DELETE FROM image_blobs WHERE image_id = ?", (db_image_id,)
)
svc_db = ExportService(pid_db)
db_image = dbm.get_project_images(pid_db)[0]
db_src, db_reason = svc_db._resolveImageSource(db_image)
check("db image without a blob resolves to None", db_src is None, db_src)
check("db skip reason mentions the database",
      "database" in (db_reason or "").lower(), db_reason)


# ------------------------------------------------ server export dialog UI
from annotation_engine.ui.dialogs.export_dialog import ExportDialog

local_dialog = ExportDialog(project_id=pid2)
check("server option hidden for local project",
      not local_dialog.output_server.isVisibleTo(local_dialog))
local_dialog.close()

remote_dialog = ExportDialog(project_id=pid3)
check("server option visible for SSH project",
      remote_dialog.output_server.isVisibleTo(remote_dialog))
check("server path defaults to <remote_dir>/exports",
      remote_dialog.server_path.text() == "/data/exports",
      remote_dialog.server_path.text())

emitted = []
remote_dialog.exportToServerRequested.connect(emitted.append)
remote_dialog.output_server.setChecked(True)
remote_dialog.doExport()
check("server export emits options", len(emitted) == 1, emitted)
if emitted:
    payload = emitted[0]
    check("emit carries remote path", payload.get("remote_path") == "/data/exports",
          payload.get("remote_path"))
    check("emit carries format flags", "want_yolo" in payload and "want_labelme" in payload)
    check("emit carries split options", "use_split" in payload
          and "split_distribution" in payload)
remote_dialog.close()

# ------------------------------------------- local export runs as a job
import types
from annotation_engine.ui.main_window_mixins.export import ExportMixin


class _LocalExportHarness(ExportMixin):
    """Minimal host for ``_exportLocally``: runs the worker inline but records
    that it was dispatched through the background-job queue."""

    def __init__(self, project_id):
        self.current_project_id = project_id
        self.jobs = []
        self.messages = []
        self.status_bar = types.SimpleNamespace(
            showMessage=lambda text, timeout=0: self.messages.append(text)
        )

    def _exportImageResolver(self, project_id):
        return lambda image: None

    def _runBackgroundJob(self, job_type, worker, on_done, on_error, *,
                          title):
        self.jobs.append((job_type, title))
        on_done(worker(progress_callback=lambda percent, message: None))
        return "job-1"


finished = []


class _FakeDialog:
    def finishExport(self, ok, message, output_dir="", details=""):
        finished.append((ok, message, output_dir, details))


harness = _LocalExportHarness(pid2)
out_local = TMP / "out_local"
harness._exportLocally(
    {
        'want_yolo': True, 'want_labelme': True, 'use_split': False,
        'split_distribution': {'train': 1.0, 'val': 0.0, 'test': 0.0},
        'include_bboxes': True, 'include_obb': True,
        'include_polygons': True, 'include_keypoints': True,
        'output_dir': str(out_local),
    },
    _FakeDialog(),
)
check("local export is queued as a background job",
      bool(harness.jobs) and harness.jobs[0][0] == "export", harness.jobs)
check("local export writes yolo labels",
      (out_local / "yolo" / "labels").is_dir(), out_local)
check("local export writes labelme labels",
      (out_local / "labelme" / "labels").is_dir(), out_local)
check("local export reports success with output dir",
      bool(finished) and finished[0][0] and finished[0][2] == str(out_local),
      finished)

# A skipped image is reported by name in the message and details pane.
finished.clear()
harness_skip = _LocalExportHarness(pid_err)
out_local_skip = TMP / "out_local_skip"
harness_skip._exportLocally(
    {
        'want_yolo': True, 'want_labelme': False, 'use_split': False,
        'split_distribution': {'train': 1.0, 'val': 0.0, 'test': 0.0},
        'include_bboxes': True, 'include_obb': True,
        'include_polygons': True, 'include_keypoints': True,
        'output_dir': str(out_local_skip),
    },
    _FakeDialog(),
)
check("local export reports skipped images in the message",
      bool(finished) and "x.png" in finished[0][1], finished)
check("local export puts the skip list in the details pane",
      bool(finished) and len(finished[0]) > 3 and "x.png" in finished[0][3],
      finished)

# The dialog emits a request instead of exporting inline.
local_request = []
local_dialog = ExportDialog(project_id=pid2)
local_dialog.exportToLocalRequested.connect(local_request.append)
local_dialog.doExport()
check("local dialog emits an export request", len(local_request) == 1,
      local_request)
if local_request:
    request = local_request[0]
    check("local request carries an output dir", bool(request.get("output_dir")),
          request)
    check("local request carries format flags",
          "want_yolo" in request and "want_labelme" in request, request)
    check("local request writes nothing synchronously",
          not (Path(request["output_dir"]) / "yolo").exists()
          and not (Path(request["output_dir"]) / "labelme").exists(),
          request["output_dir"])
local_dialog.close()

# ----------------------------------------------- annotations are batch-loaded
# Item 2: the service must fetch every annotation in one query, not one per
# image (and not twice — once for categories, once for the export loop).
import annotation_engine.services.export_service as es_mod

_orig_batch = es_mod.get_project_annotations
_batch_calls = []


def _counting_batch(project_id):
    _batch_calls.append(project_id)
    return _orig_batch(project_id)


es_mod.get_project_annotations = _counting_batch
try:
    svc_batch = ExportService(pid2)
    svc_batch.export_yolo(TMP / "out_batch", use_split=False)
finally:
    es_mod.get_project_annotations = _orig_batch

check("annotations are loaded once per service", len(_batch_calls) == 1,
      _batch_calls)
check("service exposes a batch annotation map",
      isinstance(svc_batch.annotations, dict), type(svc_batch.annotations))

# -------------------------------------- corrupt annotation does not abort export
# get_project_annotations skips a bad JSON row; export must still finish and
# write the annotations that are valid.
pid5 = dbm.create_project("Corrupt", TMP / "projects")
base5 = Path(dbm.get_project(pid5)["base_path"])
(base5 / "images").mkdir(parents=True, exist_ok=True)
for name in ("good.png", "bad.png"):
    pm = QPixmap(10, 10)
    pm.fill(QColor("white"))
    pm.save(str(base5 / "images" / name))
good_id = dbm.add_image(pid5, "good.png", "images/good.png", 10, 10, 0, None)
bad_id = dbm.add_image(pid5, "bad.png", "images/bad.png", 10, 10, 0, None)
dbm.save_annotation(good_id, {
    "version": "5.4.1", "flags": {}, "imagePath": "../images/good.png",
    "imageData": None, "imageHeight": 10, "imageWidth": 10,
    "shapes": [{"label": "box", "shape_type": "rectangle",
                "points": [[1, 1], [9, 9]], "flags": {}, "group_id": None,
                "description": "", "mask": None}],
})
dbm.get_database().execute(
    "INSERT INTO annotations (image_id, data) VALUES (?, ?)",
    (bad_id, "{ this is not json"),
)

svc5 = ExportService(pid5)
out_corrupt = TMP / "out_corrupt"
try:
    ok_corrupt = svc5.export_yolo(out_corrupt, use_split=False)
    corrupt_error = None
except Exception as exc:  # noqa: BLE001 - the test wants the message
    ok_corrupt = False
    corrupt_error = str(exc)

check("corrupt annotation does not abort the export", ok_corrupt, corrupt_error)
check("valid image still exported beside a corrupt one",
      (out_corrupt / "labels" / "good.txt").exists(), out_corrupt)

# ------------------------------------------------- export failure is surfaced
# Item 3: a failure must raise with the real cause (and the image name when it
# happens mid-loop), not the old bare "export failed".
bad_out = TMP / "not_a_dir"
bad_out.write_text("x")  # parent is a file → mkdir fails
svc_fail = ExportService(pid2)
try:
    svc_fail.export_yolo(bad_out / "yolo", use_split=False)
    fail_reason = None
except Exception as exc:  # noqa: BLE001 - the test wants the message
    fail_reason = str(exc)
check("export failure surfaces the real cause",
      fail_reason is not None and "export failed" not in fail_reason.lower(),
      fail_reason)

# A mid-loop failure is collected per image and the export keeps going.
pid6 = dbm.create_project("BadImage", TMP / "projects")
base6 = Path(dbm.get_project(pid6)["base_path"])
(base6 / "images").mkdir(parents=True, exist_ok=True)
(base6 / "images" / "bad.png").mkdir()  # a directory where a file is expected
dbm.add_image(pid6, "bad.png", "images/bad.png", 10, 10, 0, None)
svc6 = ExportService(pid6)
ok6 = svc6.export_yolo(TMP / "out_badimg", use_split=False)
check("bad image does not abort the export", ok6, ok6)
check("bad image is recorded as failed", svc6.failed_images == 1, svc6.failed)
if svc6.failed:
    check("failed record names the image",
          svc6.failed[0]["filename"] == "bad.png", svc6.failed)
    check("failed record carries the real reason",
          "errno" in (svc6.failed[0]["reason"] or "").lower()
          or "directory" in (svc6.failed[0]["reason"] or "").lower(),
          svc6.failed[0]["reason"])

# A good image beside a bad one still exports; only the bad one is collected.
pid7 = dbm.create_project("Mixed", TMP / "projects")
base7 = Path(dbm.get_project(pid7)["base_path"])
(base7 / "images").mkdir(parents=True, exist_ok=True)
pm = QPixmap(10, 10)
pm.fill(QColor("white"))
pm.save(str(base7 / "images" / "good.png"))
(base7 / "images" / "bad.png").mkdir()
dbm.add_image(pid7, "good.png", "images/good.png", 10, 10, 0, None)
dbm.add_image(pid7, "bad.png", "images/bad.png", 10, 10, 0, None)
svc7 = ExportService(pid7)
out_mixed = TMP / "out_mixed"
ok7 = svc7.export_yolo(out_mixed, use_split=False)
check("mixed export still succeeds", ok7, ok7)
check("good image is exported beside a bad one",
      (out_mixed / "labels" / "good.txt").exists(), out_mixed)
check("only the bad image is collected", svc7.failed_images == 1, svc7.failed)

print()
if failures:
    print(f"FINAL_EXPORT_FAILED: {failures}")
    sys.exit(1)
print("FINAL_EXPORT_OK")
